//! WebAssembly bridge (`holo3-wasm`) exposing **3Holo** to `@3holo/web` over a batched
//! command buffer, with full Dual-WASM (`webgpu` + `webgl`) support and Studio telemetry.

pub mod command_buffer;

use holo3::Engine;
use holo3::assets::{GltfAsset, build_sample_skinned_glb, import_gltf_into_world, load_gltf_bytes};
use holo3::core::{Handle, Result, Transform, Vec3};
use holo3::gameplay::animation::{AnimationMixer, Skeleton, apply_skinning_to_mesh};
use holo3::gameplay::audio::{AudioListener, SpatialAudioEngine};
use holo3::gameplay::physics::{CharacterController, PhysicsWorld};
use holo3::world::{Layers, MaterialRef, MeshHandle};
use serde::Serialize;

/// Lightweight node summary serialized for the **3Holo Studio** Outliner panel.
#[derive(Debug, Clone, Serialize)]
pub struct OutlinerEntry {
    /// Packed `u64` handle formatted as string for JS precision safety.
    pub handle: String,
    /// Node name.
    pub name: String,
    /// Optional parent packed handle string.
    pub parent: Option<String>,
    /// Local visibility flag.
    pub visible: bool,
    /// World position `[x, y, z]`.
    pub position: [f32; 3],
    /// Kind label (`"Mesh"`, `"Camera"`, `"Light"`, `"Group"`).
    pub kind: &'static str,
}

struct ActiveSkinnedAsset {
    asset: GltfAsset,
    skeleton: Skeleton,
    mixer: AnimationMixer,
    mesh_handle: MeshHandle,
}

/// Platform-independent runtime backing [`HoloWasmApp`] (testable natively without a browser!).
pub struct HoloAppRuntime {
    /// Core 3Holo engine (World + Render Graph + Time).
    pub engine: Engine,
    /// Built-in collision world for web games.
    pub physics: PhysicsWorld,
    /// Built-in kinematic character controller.
    pub character: CharacterController,
    /// Spatial 3D audio mixer.
    pub audio: SpatialAudioEngine,
    /// Active skinned glTF assets animated every frame.
    skinned: Vec<ActiveSkinnedAsset>,
    /// Shared primitive mesh handles so repeated spawns automatically GPU-instance!
    shared_box: Option<MeshHandle>,
    shared_sphere: Option<MeshHandle>,
    shared_plane: Option<MeshHandle>,
    shared_torus: Option<MeshHandle>,
    shared_cylinder: Option<MeshHandle>,
}

impl HoloAppRuntime {
    /// Wraps an initialized [`Engine`] with physics, character controller, and audio state.
    pub fn new(engine: Engine) -> Self {
        Self {
            engine,
            physics: PhysicsWorld::new(),
            character: CharacterController::default(),
            audio: SpatialAudioEngine::new(),
            skinned: Vec::new(),
            shared_box: None,
            shared_sphere: None,
            shared_plane: None,
            shared_torus: None,
            shared_cylinder: None,
        }
    }

    /// Executes a batched command buffer from `@3holo/web`.
    pub fn execute_commands(&mut self, opcodes: &[u32], floats: &[f32]) -> u32 {
        command_buffer::execute_command_batch(&mut self.engine, opcodes, floats)
    }

    /// Spawns a procedural primitive reusing a shared mesh handle so multiple objects
    /// collapse automatically into ONE instanced GPU draw call!
    pub fn spawn_primitive(
        &mut self,
        kind: u32,
        name: &str,
        mat_handle: u64,
        is_instance: bool,
        pos: Vec3,
        scale: Vec3,
    ) -> Result<u64> {
        let mesh_h = match kind {
            0 => {
                if let Some(h) = self.shared_box {
                    h
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::box_mesh(1.0, 1.0, 1.0))?;
                    self.shared_box = Some(h);
                    h
                }
            }
            1 => {
                if let Some(h) = self.shared_sphere {
                    h
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::uv_sphere_mesh(0.5, 36, 24))?;
                    self.shared_sphere = Some(h);
                    h
                }
            }
            2 => {
                if let Some(h) = self.shared_plane {
                    h
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::plane_mesh(1.0, 1.0, 4, 4))?;
                    self.shared_plane = Some(h);
                    h
                }
            }
            3 => {
                if let Some(h) = self.shared_torus {
                    h
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::torus_mesh(0.65, 0.2, 24, 36))?;
                    self.shared_torus = Some(h);
                    h
                }
            }
            _ => {
                if let Some(h) = self.shared_cylinder {
                    h
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::cylinder_mesh(0.5, 0.5, 1.0, 28))?;
                    self.shared_cylinder = Some(h);
                    h
                }
            }
        };

        let mat_ref = if is_instance {
            MaterialRef::Instance(Handle::from_u64(mat_handle))
        } else {
            MaterialRef::Master(Handle::from_u64(mat_handle))
        };
        let node = self.engine.world.spawn_mesh(
            name,
            mesh_h,
            mat_ref,
            Transform::from_trs(pos, holo3::core::Quat::IDENTITY, scale),
        )?;
        Ok(node.to_u64())
    }

    /// Loads a GLB binary payload (or built-in sample character when `bytes` is empty) and starts its animation.
    pub fn load_glb_and_animate(&mut self, name: &str, bytes: &[u8], pos: Vec3) -> Result<u64> {
        let owned = if bytes.is_empty() {
            build_sample_skinned_glb()
        } else {
            bytes.to_vec()
        };
        let asset = load_gltf_bytes(&owned)?;
        let imported = import_gltf_into_world(&mut self.engine.world, name, &asset)?;
        self.engine
            .world
            .set_transform(imported.root, Transform::from_position(pos))?;

        if let (Some(skin), Some(mesh_handle)) =
            (asset.skins.first(), imported.meshes.first().copied())
        {
            let skeleton = Skeleton {
                name: skin.name.clone(),
                joints: skin
                    .joints
                    .iter()
                    .filter_map(|&idx| imported.nodes.get(idx).copied())
                    .collect(),
                inverse_bind_matrices: skin.inverse_bind_matrices.clone(),
            };
            let mixer = AnimationMixer::new(asset.animations.clone(), imported.nodes.clone());
            self.skinned.push(ActiveSkinnedAsset {
                asset,
                skeleton,
                mixer,
                mesh_handle,
            });
        }
        Ok(imported.root.to_u64())
    }

    /// Advances active skeletal animations and updates skinned mesh geometry before rendering.
    pub fn tick_animations(&mut self, dt: f32) {
        for entry in &mut self.skinned {
            entry.mixer.update(&mut self.engine.world, dt);
        }
        if !self.skinned.is_empty() {
            self.engine.world.propagate_transforms();
            for entry in &self.skinned {
                let palette = entry.skeleton.compute_joint_palette(&self.engine.world);
                if let (Some(base_loaded), Some(live_mesh)) = (
                    entry.asset.meshes.first(),
                    self.engine.world.meshes.get_mut(entry.mesh_handle),
                ) && let Some(influences) = base_loaded.skin_influences.as_deref()
                {
                    apply_skinning_to_mesh(&base_loaded.mesh, influences, &palette, live_mesh);
                }
            }
        }
    }

    /// Casts a picking ray from normalized screen coords `ndc_x, ndc_y` in `[-1, 1]`.
    pub fn raycast_screen(&mut self, ndc_x: f32, ndc_y: f32) -> u64 {
        self.engine.world.propagate_transforms();
        let Some(cam_node) = self.engine.world.active_camera else {
            return 0;
        };
        let Ok(Some(cam)) = self.engine.world.camera(cam_node).map(|c| c.copied()) else {
            return 0;
        };
        let Ok(cam_world) = self.engine.world.world_matrix(cam_node) else {
            return 0;
        };
        let ray = cam.screen_ray(cam_world, ndc_x, ndc_y);
        self.engine
            .world
            .raycast(&ray, 500.0, Layers::DEFAULT)
            .map_or(0, |hit| hit.node.to_u64())
    }

    /// Produces a JSON snapshot of the live scene outliner for **3Holo Studio**.
    pub fn outliner_json(&mut self) -> String {
        self.engine.world.propagate_transforms();
        let mut entries = Vec::new();
        for node in self.engine.world.nodes() {
            let name = self.engine.world.name(node).unwrap_or("Node").to_owned();
            let parent = self
                .engine
                .world
                .parent(node)
                .ok()
                .flatten()
                .map(|p| p.to_u64().to_string());
            let visible = self.engine.world.is_local_visible(node).unwrap_or(true);
            let pos = self
                .engine
                .world
                .world_matrix(node)
                .map_or([0.0; 3], |m| m.w_axis.truncate().to_array());
            let kind = if self.engine.world.camera(node).ok().flatten().is_some() {
                "Camera"
            } else if self.engine.world.light(node).ok().flatten().is_some() {
                "Light"
            } else if self
                .engine
                .world
                .mesh_attachment(node)
                .ok()
                .flatten()
                .is_some()
            {
                "Mesh"
            } else {
                "Group"
            };
            entries.push(OutlinerEntry {
                handle: node.to_u64().to_string(),
                name,
                parent,
                visible,
                position: pos,
                kind,
            });
        }
        serde_json::to_string(&entries).unwrap_or_else(|_| "[]".to_owned())
    }

    /// Syncs the spatial audio listener to the active camera node.
    pub fn sync_audio_listener(&mut self) {
        if let Some(cam_node) = self.engine.world.active_camera
            && let Ok(t) = self.engine.world.transform(cam_node)
        {
            self.audio.listener = AudioListener::from_transform(&t, Vec3::ZERO);
        }
    }
}

// =============================================================================
// Browser wasm-bindgen API surface (compiled for wasm32-unknown-unknown)
// =============================================================================
#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use holo3::assets::DecodedImage;
    use holo3::core::{Lumens, Lux};
    use holo3::gameplay::audio::WebSpatialAudio;
    use holo3::render::{ParticleEmitterConfig, Renderer, wgpu};
    use holo3::world::{Material, MaterialInstance, SkyMode};
    use wasm_bindgen::prelude::*;

    use super::*;

    /// Browser handle for the **3Holo** WebAssembly engine consumed by `@3holo/web`.
    #[wasm_bindgen]
    pub struct HoloWasmApp {
        runtime: HoloAppRuntime,
        web_audio: Option<WebSpatialAudio>,
    }

    fn js_err(msg: impl core::fmt::Display) -> JsValue {
        JsValue::from_str(&msg.to_string())
    }

    #[wasm_bindgen]
    impl HoloWasmApp {
        /// Asynchronously initializes 3Holo on an HTML `<canvas>` element using the active backend
        /// (slim WebGPU or WebGL2 fallback depending on the dynamically loaded WASM binary).
        pub async fn create(
            canvas: web_sys::HtmlCanvasElement,
            width: u32,
            height: u32,
        ) -> core::result::Result<Self, JsValue> {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..Default::default()
            });
            let surface = instance
                .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
                .map_err(|e| js_err(format!("create_surface failed: {e}")))?;
            let renderer =
                Renderer::new_with_surface_async(&instance, surface, width.max(1), height.max(1))
                    .await
                    .map_err(js_err)?;
            let mut engine = Engine::from_renderer(renderer);
            engine
                .set_perspective_camera(Vec3::new(0.0, 3.2, 8.0), Vec3::new(0.0, 0.8, 0.0), 50.0)
                .map_err(js_err)?;
            Ok(Self {
                runtime: HoloAppRuntime::new(engine),
                web_audio: None,
            })
        }

        /// Resizes the canvas swapchain and offscreen HDR/Bloom/Depth targets.
        pub fn resize(&mut self, width: u32, height: u32) {
            self.runtime.engine.renderer.resize(width, height);
        }

        /// Registers a procedural studio grid texture and attaches it to a PBR material.
        pub fn add_studio_grid_material(
            &mut self,
            name: &str,
            size: u32,
            cells: u32,
            roughness: f32,
        ) -> core::result::Result<u64, JsValue> {
            let tex = self
                .runtime
                .engine
                .add_texture_image(
                    "procedural://studio_grid",
                    &DecodedImage::procedural_studio_grid(size, cells),
                    true,
                )
                .map_err(js_err)?;
            let mut mat = Material::pbr(name, [0.88, 0.90, 0.94, 1.0], 0.08, roughness);
            mat.surface.base_color_map = Some(tex);
            let h = self
                .runtime
                .engine
                .world
                .add_material(mat)
                .map_err(js_err)?;
            Ok(h.to_u64())
        }

        /// Creates a master PBR material and returns its packed `u64` handle.
        #[allow(clippy::too_many_arguments)]
        pub fn add_pbr_material(
            &mut self,
            name: &str,
            r: f32,
            g: f32,
            b: f32,
            a: f32,
            metallic: f32,
            roughness: f32,
            clearcoat: f32,
            emissive_r: f32,
            emissive_g: f32,
            emissive_b: f32,
            emissive_strength: f32,
        ) -> core::result::Result<u64, JsValue> {
            let mut mat = Material::pbr(name, [r, g, b, a], metallic, roughness);
            mat.surface.clearcoat = clearcoat.clamp(0.0, 1.0);
            mat.surface.emissive = [emissive_r, emissive_g, emissive_b];
            mat.surface.emissive_strength = emissive_strength.max(0.0);
            let h = self
                .runtime
                .engine
                .world
                .add_material(mat)
                .map_err(js_err)?;
            Ok(h.to_u64())
        }

        /// Creates a lightweight UE5-style MaterialInstance inheriting from `parent_handle`.
        #[allow(clippy::too_many_arguments)]
        pub fn add_material_instance(
            &mut self,
            name: &str,
            parent_handle: u64,
            r: f32,
            g: f32,
            b: f32,
            a: f32,
            metallic: f32,
            roughness: f32,
            clearcoat: f32,
        ) -> core::result::Result<u64, JsValue> {
            let mut inst = MaterialInstance::new(name, Handle::from_u64(parent_handle));
            inst.overrides.base_color = Some([r, g, b, a]);
            inst.overrides.metallic = Some(metallic);
            inst.overrides.roughness = Some(roughness);
            inst.overrides.clearcoat = Some(clearcoat);
            let h = self
                .runtime
                .engine
                .add_material_instance(inst)
                .map_err(js_err)?;
            Ok(h.to_u64())
        }

        /// Spawns a shared procedural mesh (`0=box, 1=sphere, 2=plane, 3=torus, 4=cylinder`).
        #[allow(clippy::too_many_arguments)]
        pub fn spawn_primitive(
            &mut self,
            kind: u32,
            name: &str,
            mat_handle: u64,
            is_instance: bool,
            px: f32,
            py: f32,
            pz: f32,
            sx: f32,
            sy: f32,
            sz: f32,
        ) -> core::result::Result<u64, JsValue> {
            self.runtime
                .spawn_primitive(
                    kind,
                    name,
                    mat_handle,
                    is_instance,
                    Vec3::new(px, py, pz),
                    Vec3::new(sx, sy, sz),
                )
                .map_err(js_err)
        }

        /// Despawns a node and its descendants cleanly, invalidating stale handles.
        pub fn despawn_node(&mut self, handle: u64) -> core::result::Result<u32, JsValue> {
            let n = self
                .runtime
                .engine
                .world
                .despawn_node(Handle::from_u64(handle))
                .map_err(js_err)?;
            Ok(n as u32)
        }

        /// Spawns a shadow-casting physical directional sun light.
        pub fn add_sun(
            &mut self,
            name: &str,
            lux: f32,
            px: f32,
            py: f32,
            pz: f32,
        ) -> core::result::Result<u64, JsValue> {
            let h = self
                .runtime
                .engine
                .add_sun(name, Lux(lux), Vec3::new(px, py, pz), Vec3::ZERO)
                .map_err(js_err)?;
            Ok(h.to_u64())
        }

        /// Spawns a physical point light measured in Lumens.
        #[allow(clippy::too_many_arguments)]
        pub fn add_point_light(
            &mut self,
            name: &str,
            lumens: f32,
            range: f32,
            r: f32,
            g: f32,
            b: f32,
            px: f32,
            py: f32,
            pz: f32,
        ) -> core::result::Result<u64, JsValue> {
            let h = self
                .runtime
                .engine
                .add_point_light(
                    name,
                    Lumens(lumens),
                    range,
                    Vec3::new(r, g, b),
                    Vec3::new(px, py, pz),
                )
                .map_err(js_err)?;
            Ok(h.to_u64())
        }

        /// Configures the procedural physical atmosphere sky.
        pub fn set_sky_atmosphere(
            &mut self,
            sun_elevation_deg: f32,
            sun_azimuth_deg: f32,
            ambient: f32,
        ) {
            self.runtime.engine.world.environment.sky = SkyMode::PhysicalAtmosphere {
                sun_elevation_deg,
                sun_azimuth_deg,
                turbidity: 2.2,
                rayleigh_scale: 1.0,
                mie_scale: 1.0,
            };
            self.runtime.engine.world.environment.ambient_intensity = ambient.max(0.05);
        }

        /// Enables GPU Compute (Tier 1) or fallback (Tier 0) particles.
        pub fn enable_particles(&mut self, count: u32, x: f32, y: f32, z: f32) {
            self.runtime.engine.enable_particles(ParticleEmitterConfig {
                origin: Vec3::new(x, y, z),
                gravity: Vec3::new(0.0, -2.2, 0.0),
                count,
            });
        }

        /// Disables particles and frees GPU buffers.
        pub fn disable_particles(&mut self) {
            self.runtime.engine.disable_particles();
        }

        /// Loads a binary `.glb` (or the built-in animated skinned sample when `bytes` is empty).
        pub fn load_glb(
            &mut self,
            name: &str,
            bytes: &[u8],
            px: f32,
            py: f32,
            pz: f32,
        ) -> core::result::Result<u64, JsValue> {
            self.runtime
                .load_glb_and_animate(name, bytes, Vec3::new(px, py, pz))
                .map_err(js_err)
        }

        /// Executes a packed command buffer in ONE JS -> WASM boundary crossing.
        pub fn execute_commands(&mut self, opcodes: &[u32], floats: &[f32]) -> u32 {
            self.runtime.execute_commands(opcodes, floats)
        }

        /// Raycasts from normalized screen coordinates `[-1, 1]` and returns the picked node handle (`0` = miss).
        pub fn raycast_screen(&mut self, ndc_x: f32, ndc_y: f32) -> u64 {
            self.runtime.raycast_screen(ndc_x, ndc_y)
        }

        /// Adds a solid static box collider to the built-in Rust physics world.
        #[allow(clippy::too_many_arguments)]
        pub fn add_physics_box(
            &mut self,
            tag: u32,
            cx: f32,
            cy: f32,
            cz: f32,
            hx: f32,
            hy: f32,
            hz: f32,
        ) {
            self.runtime
                .physics
                .add_box(tag, Vec3::new(cx, cy, cz), Vec3::new(hx, hy, hz));
        }

        /// Adds a sphere trigger sensor (e.g., collectible crystal) to the Rust physics world.
        pub fn add_trigger_sphere(&mut self, tag: u32, cx: f32, cy: f32, cz: f32, radius: f32) {
            self.runtime
                .physics
                .add_trigger_sphere(tag, Vec3::new(cx, cy, cz), radius);
        }

        /// Sets the character controller's feet position directly.
        pub fn set_character_position(&mut self, x: f32, y: f32, z: f32) {
            self.runtime.character.position = Vec3::new(x, y, z);
            self.runtime.character.velocity = Vec3::ZERO;
        }

        /// Steps the built-in Rust `CharacterController` and returns `[x, y, z, grounded_0_or_1]`.
        pub fn step_character(&mut self, vel_x: f32, vel_z: f32, jump: bool, dt: f32) -> Vec<f32> {
            self.runtime.character.step(
                &mut self.runtime.physics,
                Vec3::new(vel_x, 0.0, vel_z),
                jump,
                dt,
            );
            let p = self.runtime.character.position;
            vec![
                p.x,
                p.y,
                p.z,
                if self.runtime.character.grounded {
                    1.0
                } else {
                    0.0
                },
            ]
        }

        /// Queries overlapping trigger sphere tags at `(x, y, z)` with `radius`.
        pub fn query_triggers(&mut self, x: f32, y: f32, z: f32, radius: f32) -> Vec<u32> {
            self.runtime
                .physics
                .query_triggers(Vec3::new(x, y, z), radius)
        }

        /// Plays a 3D HRTF spatialized chime via the Web Audio API (initializes AudioContext lazily).
        pub fn play_spatial_chime(
            &mut self,
            x: f32,
            y: f32,
            z: f32,
            freq_hz: f32,
            duration_s: f32,
        ) {
            self.runtime.sync_audio_listener();
            if self.web_audio.is_none() {
                self.web_audio = WebSpatialAudio::new().ok();
            }
            if let Some(ref wa) = self.web_audio {
                let _ = wa.play_spatial_chime(
                    &self.runtime.audio.listener,
                    Vec3::new(x, y, z),
                    freq_hz,
                    duration_s,
                );
            }
        }

        /// Advances skeletal animations and renders one frame to the HTML `<canvas>`.
        pub fn render_frame(&mut self, dt: f32) -> core::result::Result<(), JsValue> {
            self.runtime.tick_animations(dt);
            self.runtime.engine.render_frame(dt).map_err(js_err)
        }

        /// Returns JSON-serialized `FrameStats` telemetry for 3Holo Studio.
        pub fn get_stats_json(&self) -> String {
            serde_json::to_string(self.runtime.engine.stats()).unwrap_or_else(|_| "{}".to_owned())
        }

        /// Returns JSON-serialized scene outliner nodes for 3Holo Studio.
        pub fn get_outliner_json(&mut self) -> String {
            self.runtime.outliner_json()
        }

        /// Exports the live scene as a portable `.3holo` JSON string.
        pub fn export_scene_json(&self, name: &str) -> core::result::Result<String, JsValue> {
            self.runtime.engine.export_scene_json(name).map_err(js_err)
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_api::HoloWasmApp;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use holo3::core::Vec3;
    use holo3::render::DebugView;
    use holo3::world::{NodeHandle, ToneMapping};

    use super::command_buffer::*;
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn batched_command_buffer_executes_multiple_mutations_in_one_call() {
        let mut engine = Engine::headless(160, 90).unwrap();
        engine
            .set_perspective_camera(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, 50.0)
            .unwrap();
        let mat = engine
            .add_pbr_material("TestMat", [1.0, 1.0, 1.0, 1.0], 0.1, 0.5)
            .unwrap();

        let mut rt = HoloAppRuntime::new(engine);
        let node_u64 = rt
            .spawn_primitive(0, "Crate", mat.to_u64(), false, Vec3::ZERO, Vec3::ONE)
            .unwrap();

        let n_lo = node_u64 as u32;
        let n_hi = (node_u64 >> 32) as u32;
        let m_lo = mat.to_u64() as u32;
        let m_hi = (mat.to_u64() >> 32) as u32;

        // Pack 4 commands into one single batched flush!
        let opcodes = [
            CMD_SET_TRANSFORM,
            n_lo,
            n_hi,
            CMD_SET_MATERIAL,
            m_lo,
            m_hi,
            CMD_SET_POSTFX,
            1, // ACES Filmic
            1, // Bloom on
            1, // FXAA on
            CMD_SET_DEBUG_VIEW,
            1, // Normals
        ];
        let floats = [
            // Transform: pos(2, 3, -4), identity quat, scale(2, 2, 2)
            2.0, 3.0, -4.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, // Material: red metallic
            0.9, 0.1, 0.1, 1.0, 0.95, 0.15, 0.5, 0.0,
            // PostFX: exp_comp, bloom_int, bloom_thresh, sat, contrast
            0.25, 0.3, 0.9, 1.1, 1.05,
        ];

        let count = rt.execute_commands(&opcodes, &floats);
        assert_eq!(count, 4);

        let node_h: NodeHandle = Handle::from_u64(node_u64);
        assert_eq!(
            rt.engine.world.transform(node_h).unwrap().position,
            Vec3::new(2.0, 3.0, -4.0)
        );
        assert_eq!(
            rt.engine.world.post_process.tone_mapping,
            ToneMapping::AcesFilmic
        );
        assert_eq!(rt.engine.renderer.debug_view(), DebugView::Normals);

        // Verify outliner JSON generation and GLB loading inside runtime!
        let _glb_root = rt
            .load_glb_and_animate("Hero", &[], Vec3::new(-2.0, 0.0, 0.0))
            .unwrap();
        rt.tick_animations(0.5);
        let outliner = rt.outliner_json();
        assert!(outliner.contains("Crate"));
        assert!(outliner.contains("SkinnedTower"));
    }
}
