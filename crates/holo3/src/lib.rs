//! **3Holo (`holo3`)** — Modern, high-performance, game-ready 3D engine in Rust.
//!
//! Boot a physically lit PBR scene with shadows, procedural atmosphere sky, and AgX tone mapping
//! in ~15 lines of ergonomic code without heavy ECS boilerplate:
//!
//! ```no_run
//! use holo3::prelude::*;
//!
//! let mut engine = Engine::headless(1280, 720)?;
//! engine.add_sun("Sun", Lux::STUDIO_KEY, Vec3::new(6.0, 10.0, 6.0), Vec3::ZERO)?;
//! engine.set_perspective_camera(Vec3::new(0.0, 3.0, 7.0), Vec3::ZERO, 60.0)?;
//! let gold = engine.add_pbr_material("Gold", [1.0, 0.78, 0.34, 1.0], 0.95, 0.18)?;
//! engine.add_sphere("HeroSphere", 1.0, gold, Transform::from_xyz(0.0, 1.0, 0.0))?;
//! let _png_bytes = engine.render_png(0.016)?;
//! # Ok::<(), holo3::core::HoloError>(())
//! ```

pub use holo3_assets as assets;
pub use holo3_core as core;
pub use holo3_gameplay as gameplay;
pub use holo3_render as render;
pub use holo3_world as world;

use holo3_assets::{DecodedImage, box_mesh, cylinder_mesh, plane_mesh, torus_mesh, uv_sphere_mesh};
use holo3_core::{Ev100, FixedTimestep, Kelvin, Lumens, Lux, Result, Time, Transform, Vec3};
use holo3_render::{CapabilityTier, DebugView, FrameStats, ParticleEmitterConfig, Renderer};
use holo3_world::{
    Camera, ExposureMode, Light, Material, MaterialHandle, MaterialInstance,
    MaterialInstanceHandle, MaterialRef, MeshData, MeshHandle, NodeHandle, SceneDocument, SkyMode,
    TextureAsset, TextureHandle, World,
};

/// Ergonomic Three.js-simple + UE5-powered engine entry point tying together [`World`],
/// [`Renderer`], [`Time`], and [`FixedTimestep`].
pub struct Engine {
    /// Data-oriented SoA scene graph and CPU asset pools.
    pub world: World,
    /// Render Graph (RDG) `wgpu` renderer.
    pub renderer: Renderer,
    /// Variable frame clock.
    pub time: Time,
    /// Deterministic fixed-timestep simulation accumulator (60 Hz default).
    pub fixed_step: FixedTimestep,
}

impl Engine {
    /// Creates a ready-to-render headless offscreen engine (Native Vulkan/Metal/DX12).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn headless(width: u32, height: u32) -> Result<Self> {
        let renderer = Renderer::new_headless(width, height)?;
        Ok(Self::from_renderer(renderer))
    }

    /// Asynchronously creates a headless offscreen engine.
    pub async fn headless_async(width: u32, height: u32) -> Result<Self> {
        let renderer = Renderer::new_headless_async(width, height).await?;
        Ok(Self::from_renderer(renderer))
    }

    /// Wraps an already initialized [`Renderer`] (e.g., bound to a native window or Web `<canvas>`).
    pub fn from_renderer(renderer: Renderer) -> Self {
        let mut world = World::new();
        world.environment.sky = SkyMode::PhysicalAtmosphere {
            sun_elevation_deg: 34.0,
            sun_azimuth_deg: 42.0,
            turbidity: 2.0,
            rayleigh_scale: 1.0,
            mie_scale: 1.0,
        };
        Self {
            world,
            renderer,
            time: Time::new(),
            fixed_step: FixedTimestep::default(),
        }
    }

    /// Active hardware capability tier (`Tier0WebGl2`, `Tier1WebGpu`, or `Tier2Native`).
    #[inline]
    pub const fn capability_tier(&self) -> CapabilityTier {
        self.renderer.capability_tier()
    }

    /// Telemetry from the most recently rendered frame.
    #[inline]
    pub fn stats(&self) -> &FrameStats {
        self.renderer.last_frame_stats()
    }

    /// Switches the UE5-style live viewport debug buffer visualization.
    #[inline]
    pub fn set_debug_view(&mut self, view: DebugView) {
        self.renderer.set_debug_view(view);
    }

    /// Enables GPU Compute (or Tier 0 fallback) luminous 3D particles.
    pub fn enable_particles(&mut self, config: ParticleEmitterConfig) {
        self.renderer.enable_particles(config);
    }

    /// Disables particles.
    pub fn disable_particles(&mut self) {
        self.renderer.disable_particles();
    }

    /// Registers a master metallic-roughness PBR material.
    pub fn add_pbr_material(
        &mut self,
        name: impl Into<String>,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
    ) -> Result<MaterialHandle> {
        self.world
            .add_material(Material::pbr(name, base_color, metallic, roughness))
    }

    /// Registers a lightweight material instance inheriting from `parent`.
    pub fn add_material_instance(
        &mut self,
        instance: MaterialInstance,
    ) -> Result<MaterialInstanceHandle> {
        self.world.add_material_instance(instance)
    }

    /// Registers and uploads an RGBA8 texture image to the GPU immediately.
    pub fn add_texture_image(
        &mut self,
        uri: impl Into<String>,
        image: &DecodedImage,
        srgb: bool,
    ) -> Result<TextureHandle> {
        let asset = if srgb {
            TextureAsset::srgb(uri)
        } else {
            TextureAsset::linear(uri)
        };
        let handle = self.world.add_texture(asset)?;
        self.renderer.upload_texture(handle, image, srgb);
        Ok(handle)
    }

    /// Registers a custom [`MeshData`] asset.
    pub fn add_mesh_data(&mut self, mesh: MeshData) -> Result<MeshHandle> {
        self.world.add_mesh(mesh)
    }

    /// Spawns a procedural box mesh node.
    pub fn add_box(
        &mut self,
        name: impl Into<String>,
        size: Vec3,
        material: MaterialHandle,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let mesh = self.world.add_mesh(box_mesh(size.x, size.y, size.z))?;
        self.world
            .spawn_mesh(name, mesh, MaterialRef::Master(material), transform)
    }

    /// Spawns a procedural smooth UV sphere mesh node.
    pub fn add_sphere(
        &mut self,
        name: impl Into<String>,
        radius: f32,
        material: MaterialHandle,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let mesh = self.world.add_mesh(uv_sphere_mesh(radius, 36, 24))?;
        self.world
            .spawn_mesh(name, mesh, MaterialRef::Master(material), transform)
    }

    /// Spawns a procedural ground plane mesh node.
    pub fn add_plane(
        &mut self,
        name: impl Into<String>,
        width: f32,
        depth: f32,
        material: MaterialHandle,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let mesh = self.world.add_mesh(plane_mesh(width, depth, 4, 4))?;
        self.world
            .spawn_mesh(name, mesh, MaterialRef::Master(material), transform)
    }

    /// Spawns a procedural torus mesh node.
    pub fn add_torus(
        &mut self,
        name: impl Into<String>,
        major_radius: f32,
        minor_radius: f32,
        material: MaterialHandle,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let mesh = self
            .world
            .add_mesh(torus_mesh(major_radius, minor_radius, 28, 42))?;
        self.world
            .spawn_mesh(name, mesh, MaterialRef::Master(material), transform)
    }

    /// Spawns a procedural cylinder mesh node.
    pub fn add_cylinder(
        &mut self,
        name: impl Into<String>,
        radius_top: f32,
        radius_bottom: f32,
        height: f32,
        material: MaterialHandle,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let mesh = self
            .world
            .add_mesh(cylinder_mesh(radius_top, radius_bottom, height, 32))?;
        self.world
            .spawn_mesh(name, mesh, MaterialRef::Master(material), transform)
    }

    /// Spawns a shadow-casting physical directional sunlight oriented from `position` toward `target`.
    pub fn add_sun(
        &mut self,
        name: impl Into<String>,
        illuminance: Lux,
        position: Vec3,
        target: Vec3,
    ) -> Result<NodeHandle> {
        let light = Light::directional(illuminance, Vec3::ONE)
            .with_temperature(Kelvin::DAYLIGHT_D65)
            .with_shadows(true);
        self.world.spawn_light(
            name,
            light,
            Transform::from_position(position).looking_at(target, Vec3::Y),
        )
    }

    /// Spawns a physical point light measured in Lumens.
    pub fn add_point_light(
        &mut self,
        name: impl Into<String>,
        intensity: Lumens,
        range: f32,
        color: Vec3,
        position: Vec3,
    ) -> Result<NodeHandle> {
        self.world.spawn_light(
            name,
            Light::point(intensity, range, color),
            Transform::from_position(position),
        )
    }

    /// Spawns and activates a studio-calibrated perspective camera looking from `eye` toward `target`.
    pub fn set_perspective_camera(
        &mut self,
        eye: Vec3,
        target: Vec3,
        fov_y_degrees: f32,
    ) -> Result<NodeHandle> {
        let (w, h) = self.renderer.dimensions();
        let aspect = w as f32 / h.max(1) as f32;
        let mut cam = Camera::perspective(fov_y_degrees.to_radians(), aspect, 0.1, 250.0);
        cam.exposure = ExposureMode::Manual(Ev100::STUDIO);
        let node = self.world.spawn_camera(
            "MainCamera",
            cam,
            Transform::from_position(eye).looking_at(target, Vec3::Y),
        )?;
        self.world.active_camera = Some(node);
        Ok(node)
    }

    /// Renders the current world offscreen and returns PNG-encoded bytes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_png(&mut self, dt: f32) -> Result<Vec<u8>> {
        self.time.advance(dt);
        self.renderer.render_to_png(&mut self.world, dt)
    }

    /// Renders the current world to the active window or browser `<canvas>` surface.
    pub fn render_frame(&mut self, dt: f32) -> Result<()> {
        self.time.advance(dt);
        self.renderer.render_to_surface(&mut self.world, dt)
    }

    /// Exports the current world as a portable `.3holo` JSON string.
    pub fn export_scene_json(&self, name: impl Into<String>) -> Result<String> {
        SceneDocument::from_world(name, &self.world)?.to_json_pretty()
    }

    /// Loads a `.3holo` JSON snapshot, replacing the active [`World`].
    pub fn import_scene_json(&mut self, json: &str) -> Result<()> {
        self.world = SceneDocument::from_json(json)?.into_world()?;
        Ok(())
    }
}

/// Convenient prelude exporting the most commonly used 3Holo types and builders.
pub mod prelude {
    pub use crate::Engine;
    pub use holo3_assets::{
        DecodedImage, GltfTemplate, box_mesh, build_sample_skinned_glb, cylinder_mesh,
        icosphere_mesh, import_gltf_into_world, instantiate_gltf_template, load_gltf_bytes,
        plane_mesh, register_gltf_template, torus_mesh, uv_sphere_mesh,
    };
    pub use holo3_core::{
        Aabb, BoundingSphere, Bvh, Candela, Ev100, FixedTimestep, Frustum, Handle, HoloError,
        Kelvin, Lumens, Lux, Mat4, Quat, Ray, Result, Time, Transform, Vec2, Vec3, Vec4,
    };
    #[cfg(feature = "animation")]
    pub use holo3_gameplay::animation::{
        AnimationMixer, Skeleton, apply_morph_targets, apply_skinning_to_mesh,
    };
    #[cfg(feature = "audio")]
    pub use holo3_gameplay::audio::{
        AudioListener, AudioSource, DistanceModel, SpatialAudioEngine,
    };
    #[cfg(feature = "input")]
    pub use holo3_gameplay::input::{
        FirstPersonController, InputState, KeyCode, MouseButton, OrbitController,
    };
    #[cfg(feature = "physics")]
    pub use holo3_gameplay::physics::{
        CharacterController, ColliderShape, PhysicsWorld, StaticCollider,
    };
    pub use holo3_render::{
        CapabilityTier, DebugView, FrameStats, ParticleEmitterConfig, Renderer,
        bin_lights_to_tile_grid,
    };
    pub use holo3_world::{
        AlphaMode, AntiAliasing, Camera, DynamicInstancedBatch, EnvironmentSettings, ExposureMode,
        FogSettings, InstancedBatchHandle, Layers, Light, LightKind, Material, MaterialGraph,
        MaterialHandle, MaterialInstance, MaterialInstanceHandle, MaterialRef, MeshAttachment,
        MeshData, MeshHandle, NodeHandle, PbrSurface, PostProcessSettings, Projection,
        SceneDocument, ShaderNode, ShadingModel, SkyMode, TextureAsset, TextureHandle, ToneMapping,
        Vertex, World,
    };
}
