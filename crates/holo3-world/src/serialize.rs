//! `.3holo` scene serialization and deserialization (UE5-style inspectable level snapshots).

use std::collections::HashMap;

use holo3_core::{Aabb, HoloError, Result, Transform};
use serde::{Deserialize, Serialize};

use crate::camera::Camera;
use crate::environment::{EnvironmentSettings, PostProcessSettings, SkyMode};
use crate::layers::Layers;
use crate::light::Light;
use crate::material::{
    AlphaMode, Material, MaterialGraph, MaterialHandle, MaterialInstance, MaterialInstanceHandle,
    MaterialOverrides, MaterialRef, PbrSurface, ShadingModel, TextureAsset, TextureHandle,
};
use crate::mesh::{MeshData, MeshHandle};
use crate::scene::{MeshAttachment, NodeHandle, World};

/// Current `.3holo` scene format schema version.
pub const SCENE_FORMAT_VERSION: u32 = 1;

/// Serializable material reference using dense document indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SerializedMaterialRef {
    /// Index into [`SceneDocument::materials`].
    Master(u32),
    /// Index into [`SceneDocument::material_instances`].
    Instance(u32),
}

/// Serializable texture slot indices matching [`PbrSurface`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedPbrSurface {
    /// Linear base color `[r, g, b, a]`.
    pub base_color: [f32; 4],
    /// Metallic factor.
    pub metallic: f32,
    /// Perceptual roughness.
    pub roughness: f32,
    /// Emissive color.
    pub emissive: [f32; 3],
    /// HDR emissive strength.
    pub emissive_strength: f32,
    /// Normal map scale.
    pub normal_scale: f32,
    /// AO strength.
    pub occlusion_strength: f32,
    /// Index of refraction.
    pub ior: f32,
    /// Clearcoat weight.
    pub clearcoat: f32,
    /// Clearcoat roughness.
    pub clearcoat_roughness: f32,
    /// Fabric sheen color.
    pub sheen_color: [f32; 3],
    /// Fabric sheen roughness.
    pub sheen_roughness: f32,
    /// Optical transmission weight.
    pub transmission: f32,
    /// Optical volume thickness.
    pub thickness: f32,
    /// Absorption color.
    pub attenuation_color: [f32; 3],
    /// Absorption distance.
    pub attenuation_distance: f32,
    /// Subsurface color.
    pub subsurface_color: [f32; 3],
    /// Subsurface radius.
    pub subsurface_radius: f32,
    /// Specular anisotropy.
    pub anisotropy: f32,
    /// Anisotropy rotation.
    pub anisotropy_rotation: f32,
    /// Dense texture index for albedo map.
    pub base_color_map: Option<u32>,
    /// Dense texture index for metallic-roughness map.
    pub metallic_roughness_map: Option<u32>,
    /// Dense texture index for normal map.
    pub normal_map: Option<u32>,
    /// Dense texture index for occlusion map.
    pub occlusion_map: Option<u32>,
    /// Dense texture index for emissive map.
    pub emissive_map: Option<u32>,
    /// Dense texture index for clearcoat map.
    pub clearcoat_map: Option<u32>,
    /// Dense texture index for transmission map.
    pub transmission_map: Option<u32>,
}

/// Serializable master material entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedMaterial {
    /// Material name.
    pub name: String,
    /// Shading model.
    pub shading_model: ShadingModel,
    /// Physical surface parameters.
    pub surface: SerializedPbrSurface,
    /// Alpha blending mode.
    pub alpha_mode: AlphaMode,
    /// Double-sided rendering toggle.
    pub double_sided: bool,
    /// Optional composable node graph.
    pub graph: Option<MaterialGraph>,
    /// Optional raw WGSL surface hook.
    pub custom_wgsl_hook: Option<String>,
}

/// Serializable material instance overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedMaterialInstance {
    /// Instance name.
    pub name: String,
    /// Dense index into [`SceneDocument::materials`].
    pub parent: u32,
    /// Base color override.
    pub base_color: Option<[f32; 4]>,
    /// Metallic override.
    pub metallic: Option<f32>,
    /// Roughness override.
    pub roughness: Option<f32>,
    /// Emissive override.
    pub emissive: Option<[f32; 3]>,
    /// Emissive strength override.
    pub emissive_strength: Option<f32>,
    /// Clearcoat override.
    pub clearcoat: Option<f32>,
    /// Transmission override.
    pub transmission: Option<f32>,
    /// Dense index into [`SceneDocument::textures`].
    pub base_color_map: Option<u32>,
}

/// Serializable mesh attachment using dense asset indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedMeshAttachment {
    /// Dense index into [`SceneDocument::meshes`].
    pub mesh: u32,
    /// Dense material or instance reference.
    pub material: SerializedMaterialRef,
    /// Shadow caster flag.
    pub cast_shadows: bool,
    /// Shadow receiver flag.
    pub receive_shadows: bool,
}

/// Serializable scene node entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedNode {
    /// Node name.
    pub name: String,
    /// Dense index of parent node inside [`SceneDocument::nodes`].
    pub parent: Option<u32>,
    /// Local transform.
    pub transform: Transform,
    /// Explicit local bounds (if no mesh is attached or overridden).
    pub local_bounds: Option<Aabb>,
    /// Local visibility toggle.
    pub visible: bool,
    /// Layer bitmask.
    pub layers: Layers,
    /// Gameplay tags.
    pub tags: Vec<String>,
    /// Optional renderable mesh attachment.
    pub mesh: Option<SerializedMeshAttachment>,
    /// Optional camera component.
    pub camera: Option<Camera>,
    /// Optional light component.
    pub light: Option<Light>,
}

/// Serializable environment settings with dense sky texture index.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SerializedEnvironment {
    /// Sky mode (`EnvironmentMap` stores dense texture index when present).
    pub sky: SkyMode,
    /// Dense index of HDR environment texture when `sky` is `SkyMode::EnvironmentMap`.
    pub sky_texture_index: Option<u32>,
    /// Ambient/IBL fill intensity.
    pub ambient_intensity: f32,
    /// Fallback ambient RGB tint.
    pub ambient_color: [f32; 3],
    /// Fog configuration.
    pub fog: crate::environment::FogSettings,
}

/// Complete portable `.3holo` scene snapshot (level + assets + environment + PostFX).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneDocument {
    /// Schema format version ([`SCENE_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Human-readable scene title.
    pub name: String,
    /// Environment settings.
    pub environment: SerializedEnvironment,
    /// Post-processing volume settings.
    pub post_process: PostProcessSettings,
    /// Texture descriptors.
    pub textures: Vec<TextureAsset>,
    /// Master materials.
    pub materials: Vec<SerializedMaterial>,
    /// Material instances.
    pub material_instances: Vec<SerializedMaterialInstance>,
    /// CPU meshes.
    pub meshes: Vec<MeshData>,
    /// Scene graph nodes.
    pub nodes: Vec<SerializedNode>,
    /// Dense index of [`World::active_camera`] in [`Self::nodes`].
    pub active_camera: Option<u32>,
}

impl SceneDocument {
    /// Snapshots a live [`World`] into a portable [`SceneDocument`].
    pub fn from_world(name: impl Into<String>, world: &World) -> Result<Self> {
        // 1. Textures
        let mut tex_map: HashMap<TextureHandle, u32> = HashMap::new();
        let mut textures = Vec::new();
        for (handle, tex) in world.textures.iter() {
            let idx = textures.len() as u32;
            tex_map.insert(handle, idx);
            textures.push(tex.clone());
        }

        // 2. Master materials
        let mut mat_map: HashMap<MaterialHandle, u32> = HashMap::new();
        let mut materials = Vec::new();
        for (handle, mat) in world.materials.iter() {
            let idx = materials.len() as u32;
            mat_map.insert(handle, idx);
            let s = &mat.surface;
            materials.push(SerializedMaterial {
                name: mat.name.clone(),
                shading_model: mat.shading_model,
                surface: SerializedPbrSurface {
                    base_color: s.base_color,
                    metallic: s.metallic,
                    roughness: s.roughness,
                    emissive: s.emissive,
                    emissive_strength: s.emissive_strength,
                    normal_scale: s.normal_scale,
                    occlusion_strength: s.occlusion_strength,
                    ior: s.ior,
                    clearcoat: s.clearcoat,
                    clearcoat_roughness: s.clearcoat_roughness,
                    sheen_color: s.sheen_color,
                    sheen_roughness: s.sheen_roughness,
                    transmission: s.transmission,
                    thickness: s.thickness,
                    attenuation_color: s.attenuation_color,
                    attenuation_distance: s.attenuation_distance,
                    subsurface_color: s.subsurface_color,
                    subsurface_radius: s.subsurface_radius,
                    anisotropy: s.anisotropy,
                    anisotropy_rotation: s.anisotropy_rotation,
                    base_color_map: s.base_color_map.and_then(|h| tex_map.get(&h).copied()),
                    metallic_roughness_map: s
                        .metallic_roughness_map
                        .and_then(|h| tex_map.get(&h).copied()),
                    normal_map: s.normal_map.and_then(|h| tex_map.get(&h).copied()),
                    occlusion_map: s.occlusion_map.and_then(|h| tex_map.get(&h).copied()),
                    emissive_map: s.emissive_map.and_then(|h| tex_map.get(&h).copied()),
                    clearcoat_map: s.clearcoat_map.and_then(|h| tex_map.get(&h).copied()),
                    transmission_map: s.transmission_map.and_then(|h| tex_map.get(&h).copied()),
                },
                alpha_mode: mat.alpha_mode,
                double_sided: mat.double_sided,
                graph: mat.graph.clone(),
                custom_wgsl_hook: mat.custom_wgsl_hook.clone(),
            });
        }

        // 3. Material instances
        let mut inst_map: HashMap<MaterialInstanceHandle, u32> = HashMap::new();
        let mut material_instances = Vec::new();
        for (handle, inst) in world.material_instances.iter() {
            if let Some(&parent_idx) = mat_map.get(&inst.parent) {
                let idx = material_instances.len() as u32;
                inst_map.insert(handle, idx);
                material_instances.push(SerializedMaterialInstance {
                    name: inst.name.clone(),
                    parent: parent_idx,
                    base_color: inst.overrides.base_color,
                    metallic: inst.overrides.metallic,
                    roughness: inst.overrides.roughness,
                    emissive: inst.overrides.emissive,
                    emissive_strength: inst.overrides.emissive_strength,
                    clearcoat: inst.overrides.clearcoat,
                    transmission: inst.overrides.transmission,
                    base_color_map: inst
                        .overrides
                        .base_color_map
                        .and_then(|h| tex_map.get(&h).copied()),
                });
            }
        }

        // 4. Meshes
        let mut mesh_map: HashMap<MeshHandle, u32> = HashMap::new();
        let mut meshes = Vec::new();
        for (handle, mesh) in world.meshes.iter() {
            let idx = meshes.len() as u32;
            mesh_map.insert(handle, idx);
            meshes.push(mesh.clone());
        }

        // 5. Nodes
        let live_nodes: Vec<NodeHandle> = world.nodes().collect();
        let mut node_map: HashMap<NodeHandle, u32> = HashMap::with_capacity(live_nodes.len());
        for (idx, &handle) in live_nodes.iter().enumerate() {
            node_map.insert(handle, idx as u32);
        }

        let mut nodes = Vec::with_capacity(live_nodes.len());
        for &handle in &live_nodes {
            let parent = world
                .parent(handle)?
                .and_then(|p| node_map.get(&p).copied());
            let mesh = match world.mesh_attachment(handle)? {
                Some(att) => {
                    let mesh_idx = *mesh_map.get(&att.mesh).ok_or(HoloError::InvalidHandle {
                        kind: "Mesh",
                        index: att.mesh.index(),
                        generation: att.mesh.generation(),
                    })?;
                    let mat_ref = match att.material {
                        MaterialRef::Master(mh) => {
                            let idx = *mat_map.get(&mh).ok_or(HoloError::InvalidHandle {
                                kind: "Material",
                                index: mh.index(),
                                generation: mh.generation(),
                            })?;
                            SerializedMaterialRef::Master(idx)
                        }
                        MaterialRef::Instance(ih) => {
                            let idx = *inst_map.get(&ih).ok_or(HoloError::InvalidHandle {
                                kind: "MaterialInstance",
                                index: ih.index(),
                                generation: ih.generation(),
                            })?;
                            SerializedMaterialRef::Instance(idx)
                        }
                    };
                    Some(SerializedMeshAttachment {
                        mesh: mesh_idx,
                        material: mat_ref,
                        cast_shadows: att.cast_shadows,
                        receive_shadows: att.receive_shadows,
                    })
                }
                None => None,
            };

            nodes.push(SerializedNode {
                name: world.name(handle)?.to_owned(),
                parent,
                transform: world.transform(handle)?,
                local_bounds: None,
                visible: world.is_local_visible(handle)?,
                layers: world.layers(handle)?,
                tags: world.tags(handle)?.to_vec(),
                mesh,
                camera: world.camera(handle)?.copied(),
                light: world.light(handle)?.copied(),
            });
        }

        let active_camera = world
            .active_camera
            .and_then(|cam| node_map.get(&cam).copied());

        let sky_texture_index = match world.environment.sky {
            SkyMode::EnvironmentMap { texture, .. } => tex_map.get(&texture).copied(),
            _ => None,
        };

        Ok(Self {
            format_version: SCENE_FORMAT_VERSION,
            name: name.into(),
            environment: SerializedEnvironment {
                sky: world.environment.sky,
                sky_texture_index,
                ambient_intensity: world.environment.ambient_intensity,
                ambient_color: world.environment.ambient_color,
                fog: world.environment.fog,
            },
            post_process: world.post_process,
            textures,
            materials,
            material_instances,
            meshes,
            nodes,
            active_camera,
        })
    }

    /// Reconstructs a live, propagated [`World`] from this [`SceneDocument`].
    pub fn into_world(self) -> Result<World> {
        if self.format_version != SCENE_FORMAT_VERSION {
            return Err(HoloError::UnsupportedFormatVersion {
                found: self.format_version,
                supported: SCENE_FORMAT_VERSION,
            });
        }

        let mut world = World::new();
        world.post_process = self.post_process;

        // 1. Textures
        let mut tex_handles = Vec::with_capacity(self.textures.len());
        for tex in self.textures {
            tex_handles.push(world.add_texture(tex)?);
        }
        let map_tex = |idx: Option<u32>| -> Result<Option<TextureHandle>> {
            match idx {
                None => Ok(None),
                Some(i) => tex_handles
                    .get(i as usize)
                    .copied()
                    .map(Some)
                    .ok_or_else(|| HoloError::InvalidParameter {
                        name: "texture_index",
                        message: format!("texture index {i} out of bounds"),
                    }),
            }
        };

        // Environment sky remapping
        let sky = match self.environment.sky {
            SkyMode::EnvironmentMap {
                intensity,
                rotation_radians,
                ..
            } => {
                let texture =
                    map_tex(self.environment.sky_texture_index)?.unwrap_or(TextureHandle::INVALID);
                SkyMode::EnvironmentMap {
                    texture,
                    intensity,
                    rotation_radians,
                }
            }
            other => other,
        };
        world.environment = EnvironmentSettings {
            sky,
            ambient_intensity: self.environment.ambient_intensity,
            ambient_color: self.environment.ambient_color,
            fog: self.environment.fog,
        };

        // 2. Materials
        let mut mat_handles = Vec::with_capacity(self.materials.len());
        for sm in self.materials {
            let s = sm.surface;
            let mat = Material {
                name: sm.name,
                shading_model: sm.shading_model,
                surface: PbrSurface {
                    base_color: s.base_color,
                    metallic: s.metallic,
                    roughness: s.roughness,
                    emissive: s.emissive,
                    emissive_strength: s.emissive_strength,
                    normal_scale: s.normal_scale,
                    occlusion_strength: s.occlusion_strength,
                    ior: s.ior,
                    clearcoat: s.clearcoat,
                    clearcoat_roughness: s.clearcoat_roughness,
                    sheen_color: s.sheen_color,
                    sheen_roughness: s.sheen_roughness,
                    transmission: s.transmission,
                    thickness: s.thickness,
                    attenuation_color: s.attenuation_color,
                    attenuation_distance: s.attenuation_distance,
                    subsurface_color: s.subsurface_color,
                    subsurface_radius: s.subsurface_radius,
                    anisotropy: s.anisotropy,
                    anisotropy_rotation: s.anisotropy_rotation,
                    base_color_map: map_tex(s.base_color_map)?,
                    metallic_roughness_map: map_tex(s.metallic_roughness_map)?,
                    normal_map: map_tex(s.normal_map)?,
                    occlusion_map: map_tex(s.occlusion_map)?,
                    emissive_map: map_tex(s.emissive_map)?,
                    clearcoat_map: map_tex(s.clearcoat_map)?,
                    transmission_map: map_tex(s.transmission_map)?,
                },
                alpha_mode: sm.alpha_mode,
                double_sided: sm.double_sided,
                graph: sm.graph,
                custom_wgsl_hook: sm.custom_wgsl_hook,
                revision: 1,
            };
            mat_handles.push(world.add_material(mat)?);
        }

        // 3. Material instances
        let mut inst_handles = Vec::with_capacity(self.material_instances.len());
        for si in self.material_instances {
            let parent = *mat_handles.get(si.parent as usize).ok_or_else(|| {
                HoloError::InvalidParameter {
                    name: "material_instance.parent",
                    message: format!("parent material index {} out of bounds", si.parent),
                }
            })?;
            let inst = MaterialInstance {
                name: si.name,
                parent,
                overrides: MaterialOverrides {
                    base_color: si.base_color,
                    metallic: si.metallic,
                    roughness: si.roughness,
                    emissive: si.emissive,
                    emissive_strength: si.emissive_strength,
                    clearcoat: si.clearcoat,
                    transmission: si.transmission,
                    base_color_map: map_tex(si.base_color_map)?,
                },
            };
            inst_handles.push(world.add_material_instance(inst)?);
        }

        // 4. Meshes
        let mut mesh_handles = Vec::with_capacity(self.meshes.len());
        for mesh in self.meshes {
            mesh_handles.push(world.add_mesh(mesh)?);
        }

        // 5. Spawn nodes (pass 1)
        let mut node_handles = Vec::with_capacity(self.nodes.len());
        let mut parent_links: Vec<(NodeHandle, u32)> = Vec::new();
        for sn in self.nodes {
            let handle = world.spawn_node(sn.name)?;
            world.set_transform(handle, sn.transform)?;
            world.set_visible(handle, sn.visible)?;
            world.set_layers(handle, sn.layers)?;
            for tag in sn.tags {
                world.add_tag(handle, tag)?;
            }
            if let Some(att) = sn.mesh {
                let mesh = *mesh_handles.get(att.mesh as usize).ok_or_else(|| {
                    HoloError::InvalidParameter {
                        name: "node.mesh",
                        message: format!("mesh index {} out of bounds", att.mesh),
                    }
                })?;
                let material = match att.material {
                    SerializedMaterialRef::Master(idx) => {
                        let h = *mat_handles.get(idx as usize).ok_or_else(|| {
                            HoloError::InvalidParameter {
                                name: "node.material",
                                message: format!("material index {idx} out of bounds"),
                            }
                        })?;
                        MaterialRef::Master(h)
                    }
                    SerializedMaterialRef::Instance(idx) => {
                        let h = *inst_handles.get(idx as usize).ok_or_else(|| {
                            HoloError::InvalidParameter {
                                name: "node.material_instance",
                                message: format!("material instance index {idx} out of bounds"),
                            }
                        })?;
                        MaterialRef::Instance(h)
                    }
                };
                world.set_mesh_attachment(
                    handle,
                    Some(MeshAttachment {
                        mesh,
                        material,
                        cast_shadows: att.cast_shadows,
                        receive_shadows: att.receive_shadows,
                    }),
                )?;
            } else if let Some(bounds) = sn.local_bounds {
                world.set_local_bounds(handle, bounds)?;
            }
            if let Some(cam) = sn.camera {
                world.set_camera(handle, Some(cam))?;
            }
            if let Some(light) = sn.light {
                world.set_light(handle, Some(light))?;
            }
            if let Some(p_idx) = sn.parent {
                parent_links.push((handle, p_idx));
            }
            node_handles.push(handle);
        }

        // 6. Wire parent links (pass 2)
        for (child, p_idx) in parent_links {
            let parent =
                *node_handles
                    .get(p_idx as usize)
                    .ok_or_else(|| HoloError::InvalidParameter {
                        name: "node.parent",
                        message: format!("parent node index {p_idx} out of bounds"),
                    })?;
            world.set_parent(child, Some(parent))?;
        }

        if let Some(cam_idx) = self.active_camera {
            let cam_handle =
                *node_handles
                    .get(cam_idx as usize)
                    .ok_or_else(|| HoloError::InvalidParameter {
                        name: "active_camera",
                        message: format!("active_camera index {cam_idx} out of bounds"),
                    })?;
            world.active_camera = Some(cam_handle);
        }

        world.propagate_transforms();
        Ok(world)
    }

    /// Serializes this document to pretty-printed `.3holo` JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| HoloError::Serialization(e.to_string()))
    }

    /// Deserializes a `.3holo` JSON string into a [`SceneDocument`].
    pub fn from_json(json: &str) -> Result<Self> {
        let doc: Self =
            serde_json::from_str(json).map_err(|e| HoloError::Serialization(e.to_string()))?;
        if doc.format_version != SCENE_FORMAT_VERSION {
            return Err(HoloError::UnsupportedFormatVersion {
                found: doc.format_version,
                supported: SCENE_FORMAT_VERSION,
            });
        }
        Ok(doc)
    }
}
