//! WebAssembly bridge (`holo3-wasm`) exposing **3Holo** to `@3holo/web` over a batched
//! command buffer, with full Dual-WASM (`webgpu` + `webgl`) support and Studio telemetry.

pub mod command_buffer;

use std::collections::HashMap;

use holo3::Engine;
use holo3::assets::{
    GltfAsset, GltfTemplate, build_sample_skinned_glb, instantiate_gltf_template, load_gltf_bytes,
    register_gltf_template,
};
use holo3::core::{Handle, HoloError, Quat, Result, Transform, Vec3};
use holo3::gameplay::animation::{AnimationMixer, Skeleton, apply_skinning_to_mesh};
use holo3::gameplay::audio::{AudioListener, SpatialAudioEngine};
use holo3::gameplay::physics::{CharacterController, PhysicsWorld};
use holo3::world::{
    DynamicInstancedBatch, InstancedBatchHandle, Layers, MaterialRef, MeshHandle, NodeHandle,
};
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
    mesh_node: NodeHandle,
}

/// Fast 128-bit dual-seed FNV-1a content key for automatic GLB template deduplication.
fn glb_content_key(bytes: &[u8]) -> (u64, u64, usize) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= u64::from(b).wrapping_add(0x9e37_79b9);
    }
    (h1, h2, bytes.len())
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
    /// Cached glTF/GLB templates indexed by `template_id` so repeated spawns GPU-instance automatically!
    glb_templates: Vec<GltfTemplate>,
    /// Content hash `(fnv1, fnv2, byte_len) -> template_id` for automatic `load_glb` deduplication.
    glb_hash_index: HashMap<(u64, u64, usize), u32>,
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
            glb_templates: Vec::new(),
            glb_hash_index: HashMap::new(),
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

    fn shared_primitive_mesh(&mut self, kind: u32) -> Result<MeshHandle> {
        match kind {
            0 => {
                if let Some(h) = self.shared_box {
                    Ok(h)
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::box_mesh(1.0, 1.0, 1.0))?;
                    self.shared_box = Some(h);
                    Ok(h)
                }
            }
            1 => {
                if let Some(h) = self.shared_sphere {
                    Ok(h)
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::uv_sphere_mesh(0.5, 36, 24))?;
                    self.shared_sphere = Some(h);
                    Ok(h)
                }
            }
            2 => {
                if let Some(h) = self.shared_plane {
                    Ok(h)
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::plane_mesh(1.0, 1.0, 4, 4))?;
                    self.shared_plane = Some(h);
                    Ok(h)
                }
            }
            3 => {
                if let Some(h) = self.shared_torus {
                    Ok(h)
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::torus_mesh(0.65, 0.2, 24, 36))?;
                    self.shared_torus = Some(h);
                    Ok(h)
                }
            }
            _ => {
                if let Some(h) = self.shared_cylinder {
                    Ok(h)
                } else {
                    let h = self
                        .engine
                        .add_mesh_data(holo3::assets::cylinder_mesh(0.5, 0.5, 1.0, 28))?;
                    self.shared_cylinder = Some(h);
                    Ok(h)
                }
            }
        }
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
        let mesh_h = self.shared_primitive_mesh(kind)?;
        let mat_ref = if is_instance {
            MaterialRef::Instance(Handle::from_u64(mat_handle))
        } else {
            MaterialRef::Master(Handle::from_u64(mat_handle))
        };
        let node = self.engine.world.spawn_mesh(
            name,
            mesh_h,
            mat_ref,
            Transform::from_trs(pos, Quat::IDENTITY, scale),
        )?;
        Ok(node.to_u64())
    }

    /// Creates a high-throughput [`DynamicInstancedBatch`] backed by a shared procedural primitive.
    pub fn create_instanced_batch(
        &mut self,
        kind: u32,
        name: &str,
        mat_handle: u64,
        is_instance: bool,
        count: u32,
        cast_shadows: bool,
    ) -> Result<u64> {
        let mesh_h = self.shared_primitive_mesh(kind)?;
        let mat_ref = if is_instance {
            MaterialRef::Instance(Handle::from_u64(mat_handle))
        } else {
            MaterialRef::Master(Handle::from_u64(mat_handle))
        };
        let mut batch = DynamicInstancedBatch::new(name, mesh_h, mat_ref, count as usize);
        batch.cast_shadows = cast_shadows;
        let handle = self.engine.world.add_instanced_batch(batch)?;
        Ok(handle.to_u64())
    }

    /// Creates a [`DynamicInstancedBatch`] with a custom-tessellation UV sphere mesh.
    #[allow(clippy::too_many_arguments)]
    pub fn create_instanced_batch_sphere(
        &mut self,
        name: &str,
        segments: u32,
        rings: u32,
        mat_handle: u64,
        is_instance: bool,
        count: u32,
        cast_shadows: bool,
    ) -> Result<u64> {
        let mesh_h = self.engine.add_mesh_data(holo3::assets::uv_sphere_mesh(
            0.5,
            segments.max(4),
            rings.max(3),
        ))?;
        let mat_ref = if is_instance {
            MaterialRef::Instance(Handle::from_u64(mat_handle))
        } else {
            MaterialRef::Master(Handle::from_u64(mat_handle))
        };
        let mut batch = DynamicInstancedBatch::new(name, mesh_h, mat_ref, count as usize);
        batch.cast_shadows = cast_shadows;
        let handle = self.engine.world.add_instanced_batch(batch)?;
        Ok(handle.to_u64())
    }

    /// Bulk-updates a [`DynamicInstancedBatch`]'s column-major 4x4 matrices (`16` floats/instance).
    pub fn update_instanced_matrices(&mut self, batch_handle: u64, matrices: &[f32]) -> u32 {
        let h: InstancedBatchHandle = Handle::from_u64(batch_handle);
        self.engine
            .world
            .instanced_batch_mut(h)
            .map_or(0, |b| b.set_matrices_slice(matrices) as u32)
    }

    /// Bulk-updates a [`DynamicInstancedBatch`]'s TRS transforms (`10` floats/instance).
    pub fn update_instanced_trs(&mut self, batch_handle: u64, trs: &[f32]) -> u32 {
        let h: InstancedBatchHandle = Handle::from_u64(batch_handle);
        self.engine
            .world
            .instanced_batch_mut(h)
            .map_or(0, |b| b.set_trs_slice(trs) as u32)
    }

    /// Bulk-updates a [`DynamicInstancedBatch`]'s `[px, py, pz, sx, sy, sz]` tuples (`6` floats/instance).
    pub fn update_instanced_positions_scales(
        &mut self,
        batch_handle: u64,
        pos_scales: &[f32],
    ) -> u32 {
        let h: InstancedBatchHandle = Handle::from_u64(batch_handle);
        self.engine
            .world
            .instanced_batch_mut(h)
            .map_or(0, |b| b.set_positions_scales_slice(pos_scales) as u32)
    }

    /// Bulk-updates a [`DynamicInstancedBatch`]'s per-instance linear RGBA colors (`4` floats/instance).
    pub fn update_instanced_colors(&mut self, batch_handle: u64, colors: &[f32]) -> u32 {
        let h: InstancedBatchHandle = Handle::from_u64(batch_handle);
        self.engine
            .world
            .instanced_batch_mut(h)
            .map_or(0, |b| b.set_colors_slice(colors) as u32)
    }

    /// Sets visibility on a [`DynamicInstancedBatch`].
    pub fn set_instanced_batch_visible(&mut self, batch_handle: u64, visible: bool) -> bool {
        let h: InstancedBatchHandle = Handle::from_u64(batch_handle);
        if let Ok(b) = self.engine.world.instanced_batch_mut(h) {
            b.visible = visible;
            true
        } else {
            false
        }
    }

    /// Removes a [`DynamicInstancedBatch`] from the world.
    pub fn remove_instanced_batch(&mut self, batch_handle: u64) -> bool {
        self.engine
            .world
            .remove_instanced_batch(Handle::from_u64(batch_handle))
    }

    /// Registers a binary `.glb` payload (or the built-in skinned sample when `bytes` is empty)
    /// into the runtime template cache, uploading embedded textures once, and returns its `template_id`.
    ///
    /// Repeated calls with identical bytes return the existing cached `template_id` in O(1).
    pub fn register_glb_template(&mut self, bytes: &[u8]) -> Result<u32> {
        let key = glb_content_key(bytes);
        if let Some(&existing_id) = self.glb_hash_index.get(&key) {
            return Ok(existing_id);
        }

        let owned;
        let payload = if bytes.is_empty() {
            owned = build_sample_skinned_glb();
            owned.as_slice()
        } else {
            bytes
        };
        let asset = load_gltf_bytes(payload)?;
        let template = register_gltf_template(&mut self.engine.world, asset)?;

        // Upload embedded GLB textures to the GPU renderer once per template.
        for (&tex_h, (_tex_asset, decoded_img)) in
            template.textures.iter().zip(template.asset.textures.iter())
        {
            self.engine
                .renderer
                .upload_texture(tex_h, decoded_img, true);
        }

        let template_id = self.glb_templates.len() as u32;
        self.glb_templates.push(template);
        self.glb_hash_index.insert(key, template_id);
        Ok(template_id)
    }

    /// Spawns a new instance from a cached GLB `template_id` with full Automatic GPU Instancing
    /// for static meshes and independent animation playback for skinned meshes.
    pub fn instantiate_glb(
        &mut self,
        template_id: u32,
        name: &str,
        transform: Transform,
    ) -> Result<u64> {
        let template = self
            .glb_templates
            .get(template_id as usize)
            .ok_or_else(|| HoloError::NotFound {
                kind: "GlbTemplate",
                name: format!("template_{template_id}"),
            })?
            .clone();

        let imported = instantiate_gltf_template(&mut self.engine.world, name, &template)?;
        self.engine.world.set_transform(imported.root, transform)?;

        if let (Some(skin), Some(mesh_handle)) = (
            template.asset.skins.first(),
            imported.meshes.first().copied(),
        ) {
            let mesh_node = template
                .asset
                .nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.skin.is_some())
                .and_then(|(idx, _)| imported.nodes.get(idx).copied())
                .unwrap_or(imported.root);
            let skeleton = Skeleton {
                name: skin.name.clone(),
                joints: skin
                    .joints
                    .iter()
                    .filter_map(|&idx| imported.nodes.get(idx).copied())
                    .collect(),
                inverse_bind_matrices: skin.inverse_bind_matrices.clone(),
            };
            let mixer =
                AnimationMixer::new(template.asset.animations.clone(), imported.nodes.clone());
            self.skinned.push(ActiveSkinnedAsset {
                asset: template.asset,
                skeleton,
                mixer,
                mesh_handle,
                mesh_node,
            });
        }
        Ok(imported.root.to_u64())
    }

    /// Loads a GLB binary payload (or built-in sample character when `bytes` is empty) and spawns
    /// it at `pos`.
    ///
    /// Automatically deduplicates identical GLB payloads through the template cache so calling
    /// `load_glb` repeatedly for foliage, trees, rocks, or props shares GPU meshes and materials
    /// and collapses into Automatic GPU Instancing!
    pub fn load_glb_and_animate(&mut self, name: &str, bytes: &[u8], pos: Vec3) -> Result<u64> {
        let template_id = self.register_glb_template(bytes)?;
        self.instantiate_glb(template_id, name, Transform::from_position(pos))
    }

    /// Deep-clones an existing scene node and its entire descendant subtree, sharing GPU meshes
    /// and materials for Automatic GPU Instancing.
    pub fn clone_node(
        &mut self,
        source_handle: u64,
        name: &str,
        transform: Transform,
    ) -> Result<u64> {
        let cloned = self
            .engine
            .world
            .clone_subtree(Handle::from_u64(source_handle), name)?;
        self.engine.world.set_transform(cloned, transform)?;
        Ok(cloned.to_u64())
    }

    /// Number of unique cached GLB templates currently held in this runtime.
    #[inline]
    pub fn glb_template_count(&self) -> usize {
        self.glb_templates.len()
    }

    /// Advances active skeletal animations and updates skinned mesh geometry before rendering.
    pub fn tick_animations(&mut self, dt: f32) {
        for entry in &mut self.skinned {
            entry.mixer.update(&mut self.engine.world, dt);
        }
        if !self.skinned.is_empty() {
            self.engine.world.propagate_transforms();
            for entry in &self.skinned {
                let palette = entry
                    .skeleton
                    .compute_joint_palette_for_mesh(&self.engine.world, entry.mesh_node);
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
            self.runtime.engine.world.environment.ambient_intensity = ambient.max(0.0);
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

        /// Registers a binary `.glb` asset once in the template cache and returns its `template_id`.
        pub fn register_glb_template(
            &mut self,
            bytes: &[u8],
        ) -> core::result::Result<u32, JsValue> {
            self.runtime.register_glb_template(bytes).map_err(js_err)
        }

        /// Spawns a GPU-instanced copy of a cached GLB template with explicit TRS transform.
        #[allow(clippy::too_many_arguments)]
        pub fn instantiate_glb(
            &mut self,
            template_id: u32,
            name: &str,
            px: f32,
            py: f32,
            pz: f32,
            qx: f32,
            qy: f32,
            qz: f32,
            qw: f32,
            sx: f32,
            sy: f32,
            sz: f32,
        ) -> core::result::Result<u64, JsValue> {
            self.runtime
                .instantiate_glb(
                    template_id,
                    name,
                    Transform::from_trs(
                        Vec3::new(px, py, pz),
                        Quat::from_xyzw(qx, qy, qz, qw),
                        Vec3::new(sx, sy, sz),
                    ),
                )
                .map_err(js_err)
        }

        /// Loads a binary `.glb` (or the built-in animated skinned sample when `bytes` is empty).
        ///
        /// Repeated calls with identical `.glb` bytes automatically reuse the cached template
        /// so all static copies share meshes/materials and collapse into GPU instanced batches.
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

        /// Deep-clones an existing scene node and its descendants, sharing GPU meshes for instancing.
        #[allow(clippy::too_many_arguments)]
        pub fn clone_node(
            &mut self,
            source_handle: u64,
            name: &str,
            px: f32,
            py: f32,
            pz: f32,
            qx: f32,
            qy: f32,
            qz: f32,
            qw: f32,
            sx: f32,
            sy: f32,
            sz: f32,
        ) -> core::result::Result<u64, JsValue> {
            self.runtime
                .clone_node(
                    source_handle,
                    name,
                    Transform::from_trs(
                        Vec3::new(px, py, pz),
                        Quat::from_xyzw(qx, qy, qz, qw),
                        Vec3::new(sx, sy, sz),
                    ),
                )
                .map_err(js_err)
        }

        /// Creates a high-throughput `DynamicInstancedBatch` backed by a shared primitive
        /// (`0=box, 1=sphere, 2=plane, 3=torus, 4=cylinder`), bypassing scene-graph and BVH overhead.
        #[allow(clippy::too_many_arguments)]
        pub fn create_instanced_batch(
            &mut self,
            kind: u32,
            name: &str,
            mat_handle: u64,
            is_instance: bool,
            count: u32,
            cast_shadows: bool,
        ) -> core::result::Result<u64, JsValue> {
            self.runtime
                .create_instanced_batch(kind, name, mat_handle, is_instance, count, cast_shadows)
                .map_err(js_err)
        }

        /// Creates a `DynamicInstancedBatch` using a custom-tessellation UV sphere (`segments x rings`).
        #[allow(clippy::too_many_arguments)]
        pub fn create_instanced_batch_sphere(
            &mut self,
            name: &str,
            segments: u32,
            rings: u32,
            mat_handle: u64,
            is_instance: bool,
            count: u32,
            cast_shadows: bool,
        ) -> core::result::Result<u64, JsValue> {
            self.runtime
                .create_instanced_batch_sphere(
                    name,
                    segments,
                    rings,
                    mat_handle,
                    is_instance,
                    count,
                    cast_shadows,
                )
                .map_err(js_err)
        }

        /// Bulk-uploads flat column-major 4x4 world matrices (`16` floats/instance) to a `DynamicInstancedBatch`.
        pub fn update_instanced_matrices(&mut self, batch_handle: u64, matrices: &[f32]) -> u32 {
            self.runtime
                .update_instanced_matrices(batch_handle, matrices)
        }

        /// Bulk-uploads packed TRS transforms (`10` floats/instance) to a `DynamicInstancedBatch`.
        pub fn update_instanced_trs(&mut self, batch_handle: u64, trs: &[f32]) -> u32 {
            self.runtime.update_instanced_trs(batch_handle, trs)
        }

        /// Bulk-uploads compact `[px, py, pz, sx, sy, sz]` tuples (`6` floats/instance) to a `DynamicInstancedBatch`.
        pub fn update_instanced_positions_scales(
            &mut self,
            batch_handle: u64,
            pos_scales: &[f32],
        ) -> u32 {
            self.runtime
                .update_instanced_positions_scales(batch_handle, pos_scales)
        }

        /// Bulk-uploads per-instance linear RGBA colors (`4` floats/instance) to a `DynamicInstancedBatch`.
        pub fn update_instanced_colors(&mut self, batch_handle: u64, colors: &[f32]) -> u32 {
            self.runtime.update_instanced_colors(batch_handle, colors)
        }

        /// Toggles visibility of a `DynamicInstancedBatch`.
        pub fn set_instanced_batch_visible(&mut self, batch_handle: u64, visible: bool) -> bool {
            self.runtime
                .set_instanced_batch_visible(batch_handle, visible)
        }

        /// Removes a `DynamicInstancedBatch` from the world.
        pub fn remove_instanced_batch(&mut self, batch_handle: u64) -> bool {
            self.runtime.remove_instanced_batch(batch_handle)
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn glb_template_cache_clone_node_and_dynamic_batch_collapse_draw_calls() {
        // Minimal valid static GLB containing 1 triangle mesh and 1 PBR material.
        let mut bin: Vec<u8> = Vec::new();
        for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let idx_off = bin.len();
        for i in [0_u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json_str = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"name":"Leaf","mesh":0}}],"materials":[{{"name":"LeafGreen","pbrMetallicRoughness":{{"baseColorFactor":[0.2,0.7,0.2,1.0],"metallicFactor":0.0,"roughnessFactor":0.8}}}}],"meshes":[{{"name":"LeafMesh","primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962}},{{"buffer":0,"byteOffset":{idx_off},"byteLength":6,"target":34963}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}]}}"#,
            bin.len()
        );
        let mut json_bytes = json_str.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut static_glb = Vec::with_capacity(total_len);
        static_glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        static_glb.extend_from_slice(&2_u32.to_le_bytes());
        static_glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        static_glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        static_glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        static_glb.extend_from_slice(&json_bytes);
        static_glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        static_glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        static_glb.extend_from_slice(&bin);

        let mut engine = Engine::headless(160, 90).unwrap();
        engine
            .set_perspective_camera(Vec3::new(0.0, 2.0, 12.0), Vec3::ZERO, 60.0)
            .unwrap();
        let mut rt = HoloAppRuntime::new(engine);

        // Call load_glb_and_animate 10 times with the same static GLB bytes:
        // must hit the template cache and collapse into ONE GPU instanced batch!
        let mut first_root = 0_u64;
        for i in 0..10 {
            let root = rt
                .load_glb_and_animate(
                    &format!("Foliage_{i}"),
                    &static_glb,
                    Vec3::new(i as f32 - 4.5, 0.0, 0.0),
                )
                .unwrap();
            if i == 0 {
                first_root = root;
            }
        }
        assert_eq!(rt.glb_template_count(), 1);

        // Also clone_node once -> shares the exact same MeshHandle (11 instances total, STILL 1 batch!)
        let cloned = rt
            .clone_node(
                first_root,
                "Foliage_Clone",
                Transform::from_xyz(0.0, 1.5, 0.0),
            )
            .unwrap();

        // Test CMD_SET_TRANSFORMS_BULK on the cloned node
        let bulk_ops = [
            CMD_SET_TRANSFORMS_BULK,
            1,
            cloned as u32,
            (cloned >> 32) as u32,
        ];
        let bulk_floats = [0.0, 1.25, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(rt.execute_commands(&bulk_ops, &bulk_floats), 1);

        // Render and verify ALL 11 static GLB foliage copies merged into 1 single batch!
        let _rgba = rt
            .engine
            .renderer
            .render_to_rgba8(&mut rt.engine.world, 0.016)
            .unwrap();
        let stats = rt.engine.stats();
        assert_eq!(stats.visible_instances, 11);
        assert_eq!(stats.instanced_batches, 1);

        // Now add a DynamicInstancedBatch of 100 boxes via runtime API -> adds only 1 more batch!
        let mat = rt
            .engine
            .add_pbr_material("BoxMat", [0.8, 0.4, 0.2, 1.0], 0.2, 0.4)
            .unwrap();
        let batch_h = rt
            .create_instanced_batch(0, "FastBoxes", mat.to_u64(), false, 100, false)
            .unwrap();
        let mut ps = Vec::with_capacity(100 * 6);
        for i in 0..100 {
            ps.extend_from_slice(&[
                ((i % 10) as f32 - 4.5) * 0.5,
                -1.0,
                ((i / 10) as f32 - 5.0) * 0.5,
                0.25,
                0.25,
                0.25,
            ]);
        }
        assert_eq!(rt.update_instanced_positions_scales(batch_h, &ps), 100);
        let _rgba2 = rt
            .engine
            .renderer
            .render_to_rgba8(&mut rt.engine.world, 0.016)
            .unwrap();
        let stats2 = rt.engine.stats();
        assert_eq!(stats2.visible_instances, 111);
        assert_eq!(stats2.instanced_batches, 2);
    }
}
