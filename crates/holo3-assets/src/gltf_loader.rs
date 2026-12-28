//! Full glTF 2.0 / GLB loader extracting meshes, PBR materials, textures, skeletons,
//! morph targets, and keyframe animation clips into `holo3-world`.

use base64::Engine as _;
use holo3_core::{HoloError, Mat4, Quat, Result, Transform, Vec3};
use holo3_world::{
    AlphaMode, Material, MaterialHandle, MaterialRef, MeshData, MeshHandle, NodeHandle,
    ShadingModel, TextureAsset, Vertex, World,
};

use crate::primitives::{compute_smooth_normals, compute_tangents};
use crate::texture::DecodedImage;

/// Per-vertex skeletal skinning weights (up to 4 joint influences per vertex).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinInfluence {
    /// Four bone indices inside [`GltfSkin::joints`].
    pub joints: [u16; 4],
    /// Normalized bone blend weights summing to `1.0`.
    pub weights: [f32; 4],
}

/// Morph target delta displacement array for a mesh primitive.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTargetData {
    /// Position delta per vertex.
    pub position_deltas: Vec<[f32; 3]>,
    /// Optional normal delta per vertex.
    pub normal_deltas: Vec<[f32; 3]>,
}

/// Loaded mesh with optional skeletal skin influences and morph targets.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedMesh {
    /// Core CPU mesh geometry ready for [`World::add_mesh`].
    pub mesh: MeshData,
    /// Optional per-vertex bone indices and weights.
    pub skin_influences: Option<Vec<SkinInfluence>>,
    /// Optional morph target deltas.
    pub morph_targets: Vec<MorphTargetData>,
    /// Material index inside [`GltfAsset::materials`], if assigned.
    pub material_index: Option<usize>,
}

/// Skeletal rig extracted from a glTF `skin`.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfSkin {
    /// Skin name.
    pub name: String,
    /// Indices into [`GltfAsset::nodes`] representing each joint in skeleton order.
    pub joints: Vec<usize>,
    /// Inverse bind-pose matrices (one per joint).
    pub inverse_bind_matrices: Vec<Mat4>,
    /// Optional root skeleton node index.
    pub skeleton_root: Option<usize>,
}

/// Keyframe interpolation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GltfInterpolation {
    /// Stepwise jump (no interpolation).
    Step,
    /// Linear (or spherical linear for quaternions).
    Linear,
    /// Hermite cubic spline (in-tangent, value, out-tangent).
    CubicSpline,
}

/// Animated transform or morph output values for one channel.
#[derive(Debug, Clone, PartialEq)]
pub enum GltfChannelOutputs {
    /// Node translation keyframes (`Vec3`).
    Translations(Vec<Vec3>),
    /// Node rotation keyframes (`Quat`).
    Rotations(Vec<Quat>),
    /// Node scale keyframes (`Vec3`).
    Scales(Vec<Vec3>),
    /// Morph target weight keyframes (flattened `keyframes * morph_count`).
    MorphWeights(Vec<f32>),
}

/// Single keyframe track targeting a node property.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfAnimationChannel {
    /// Target node index in [`GltfAsset::nodes`].
    pub target_node: usize,
    /// Interpolation curve mode.
    pub interpolation: GltfInterpolation,
    /// Monotonically increasing keyframe timestamps in seconds.
    pub timestamps: Vec<f32>,
    /// Keyframe values matching `timestamps`.
    pub outputs: GltfChannelOutputs,
}

/// Named animation clip extracted from glTF 2.0.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfAnimationClip {
    /// Clip name (e.g., `"Idle"`, `"Walk"`).
    pub name: String,
    /// Clip duration in seconds (maximum timestamp across all channels).
    pub duration: f32,
    /// Individual property channels.
    pub channels: Vec<GltfAnimationChannel>,
}

/// Node record inside a loaded [`GltfAsset`].
#[derive(Debug, Clone, PartialEq)]
pub struct GltfNode {
    /// Node name.
    pub name: String,
    /// Local transform.
    pub transform: Transform,
    /// Direct child indices inside [`GltfAsset::nodes`].
    pub children: Vec<usize>,
    /// Mesh indices in [`GltfAsset::meshes`] belonging to this node's glTF mesh.
    pub mesh_primitives: Vec<usize>,
    /// Optional skin index inside [`GltfAsset::skins`].
    pub skin: Option<usize>,
}

/// Complete decoded glTF 2.0 / GLB asset before or alongside [`World`] import.
#[derive(Debug, Clone)]
pub struct GltfAsset {
    /// Loaded meshes (one entry per glTF primitive).
    pub meshes: Vec<LoadedMesh>,
    /// Loaded PBR materials.
    pub materials: Vec<Material>,
    /// Decoded embedded textures (paired with logical URI names).
    pub textures: Vec<(TextureAsset, DecodedImage)>,
    /// Optional index into [`Self::textures`] for each material's base color texture.
    pub material_base_color_textures: Vec<Option<usize>>,
    /// Scene node descriptors.
    pub nodes: Vec<GltfNode>,
    /// Root node indices for the default scene.
    pub root_nodes: Vec<usize>,
    /// Skeletal rigs.
    pub skins: Vec<GltfSkin>,
    /// Keyframe animation clips.
    pub animations: Vec<GltfAnimationClip>,
}

/// Reusable pre-registered glTF template inside a [`World`].
///
/// Registering a GLB once via [`register_gltf_template`] and spawning copies with
/// [`instantiate_gltf_template`] shares GPU [`MeshHandle`]s and [`MaterialHandle`]s across
/// every static instance so `holo3-render` automatically merges them into instanced draw calls.
#[derive(Debug, Clone)]
pub struct GltfTemplate {
    /// Decoded glTF asset metadata (node hierarchy, skins, animations, bind-pose meshes).
    pub asset: GltfAsset,
    /// Pre-registered [`MeshHandle`] per primitive index in [`GltfAsset::meshes`].
    pub meshes: Vec<MeshHandle>,
    /// Pre-registered [`MaterialHandle`] per material index in [`GltfAsset::materials`].
    pub materials: Vec<MaterialHandle>,
    /// Pre-registered [`holo3_world::TextureHandle`] per texture index in [`GltfAsset::textures`].
    pub textures: Vec<holo3_world::TextureHandle>,
    /// Lazily created fallback material if any primitive had `material_index == None`.
    pub default_material: Option<MaterialHandle>,
}

/// Mapping returned after instantiating a [`GltfAsset`] inside a [`World`].
#[derive(Debug, Clone)]
pub struct ImportedGltf {
    /// Root scene node created to group the imported glTF hierarchy.
    pub root: NodeHandle,
    /// Map from glTF node index -> spawned [`NodeHandle`].
    pub nodes: Vec<NodeHandle>,
    /// Map from primitive index -> registered [`MeshHandle`].
    pub meshes: Vec<MeshHandle>,
    /// Map from glTF material index -> registered [`MaterialHandle`].
    pub materials: Vec<MaterialHandle>,
}

/// Parses a binary `.glb` or self-contained embedded `.gltf` byte slice into a [`GltfAsset`].
pub fn load_gltf_bytes(bytes: &[u8]) -> Result<GltfAsset> {
    let gltf = gltf::Gltf::from_slice(bytes)
        .map_err(|e| HoloError::Serialization(format!("glTF parse error: {e}")))?;

    // Resolve all buffers (binary GLB chunk or base64 data URI).
    let mut buffers: Vec<Vec<u8>> = Vec::with_capacity(gltf.buffers().len());
    for buffer in gltf.buffers() {
        let data = match buffer.source() {
            gltf::buffer::Source::Bin => gltf.blob.clone().ok_or_else(|| {
                HoloError::Serialization("GLB missing binary chunk for buffer 0".to_owned())
            })?,
            gltf::buffer::Source::Uri(uri) => decode_data_uri(uri)?,
        };
        buffers.push(data);
    }

    // Decode embedded images.
    let mut decoded_images: Vec<Option<DecodedImage>> = Vec::with_capacity(gltf.images().len());
    for img in gltf.images() {
        let decoded = match img.source() {
            gltf::image::Source::View { view, .. } => {
                let buf = buffers
                    .get(view.buffer().index())
                    .ok_or_else(|| HoloError::Serialization("invalid image buffer index".into()))?;
                let start = view.offset();
                let end = start.saturating_add(view.length());
                if end <= buf.len() {
                    DecodedImage::from_bytes(&buf[start..end]).ok()
                } else {
                    None
                }
            }
            gltf::image::Source::Uri { uri, .. } => decode_data_uri(uri)
                .ok()
                .and_then(|raw| DecodedImage::from_bytes(&raw).ok()),
        };
        decoded_images.push(decoded);
    }

    let mut textures = Vec::new();
    let mut gltf_tex_to_out: Vec<Option<usize>> = Vec::with_capacity(gltf.textures().len());
    for tex in gltf.textures() {
        let img_idx = tex.source().index();
        if let Some(Some(img)) = decoded_images.get(img_idx) {
            let out_idx = textures.len();
            let name = tex
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("gltf_tex_{}", tex.index()));
            textures.push((TextureAsset::srgb(name), img.clone()));
            gltf_tex_to_out.push(Some(out_idx));
        } else {
            gltf_tex_to_out.push(None);
        }
    }

    // Parse materials.
    let mut materials = Vec::with_capacity(gltf.materials().len());
    let mut material_base_color_textures = Vec::with_capacity(gltf.materials().len());
    for mat in gltf.materials() {
        let name = mat
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("GltfMaterial_{}", mat.index().unwrap_or(0)));
        let pbr = mat.pbr_metallic_roughness();
        let mut holo_mat = Material::pbr(
            name,
            pbr.base_color_factor(),
            pbr.metallic_factor(),
            pbr.roughness_factor(),
        );
        let base_tex_idx = pbr.base_color_texture().and_then(|info| {
            gltf_tex_to_out
                .get(info.texture().index())
                .copied()
                .flatten()
        });
        material_base_color_textures.push(base_tex_idx);
        holo_mat.surface.emissive = mat.emissive_factor();
        if let Some(strength) = mat.emissive_strength() {
            holo_mat.surface.emissive_strength = strength;
        }
        if let Some(ior) = mat.ior() {
            holo_mat.surface.ior = ior;
        }
        if let Some(trans) = mat.transmission() {
            holo_mat.surface.transmission = trans.transmission_factor();
            if holo_mat.surface.transmission > 0.01 {
                holo_mat.shading_model = ShadingModel::Transmission;
            }
        }
        if mat.unlit() {
            holo_mat.shading_model = ShadingModel::Unlit;
        }
        holo_mat.double_sided = mat.double_sided();
        holo_mat.alpha_mode = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => AlphaMode::Mask {
                cutoff: mat.alpha_cutoff().unwrap_or(0.5),
            },
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };
        materials.push(holo_mat);
    }

    // Parse meshes & primitives.
    let mut meshes = Vec::new();
    let mut gltf_mesh_to_primitives: Vec<Vec<usize>> = Vec::with_capacity(gltf.meshes().len());

    for mesh in gltf.meshes() {
        let mesh_name = mesh
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("GltfMesh_{}", mesh.index()));
        let mut prim_indices = Vec::new();

        for (p_idx, prim) in mesh.primitives().enumerate() {
            let reader = prim.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
            let Some(positions_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = positions_iter.collect();
            let v_count = positions.len();
            if v_count == 0 {
                continue;
            }

            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(Iterator::collect);
            let tangents: Option<Vec<[f32; 4]>> = reader.read_tangents().map(Iterator::collect);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; v_count]);

            let indices: Vec<u32> = reader
                .read_indices()
                .map(|iter| iter.into_u32().collect())
                .unwrap_or_else(|| (0..v_count as u32).collect());

            let mut vertices = Vec::with_capacity(v_count);
            for (i, &pos) in positions.iter().enumerate() {
                let mut v = Vertex::new(
                    pos,
                    normals
                        .as_ref()
                        .and_then(|ns| ns.get(i).copied())
                        .unwrap_or([0.0, 1.0, 0.0]),
                    uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                );
                if let Some(t) = tangents.as_ref().and_then(|ts| ts.get(i).copied()) {
                    v.tangent = t;
                }
                vertices.push(v);
            }

            if normals.is_none() {
                compute_smooth_normals(&mut vertices, &indices);
            }
            if tangents.is_none() {
                compute_tangents(&mut vertices, &indices);
            }

            let skin_influences = match (reader.read_joints(0), reader.read_weights(0)) {
                (Some(joints_iter), Some(weights_iter)) => {
                    let joints: Vec<[u16; 4]> = joints_iter.into_u16().collect();
                    let weights: Vec<[f32; 4]> = weights_iter.into_f32().collect();
                    let influences = (0..v_count)
                        .map(|i| {
                            let j = joints.get(i).copied().unwrap_or([0; 4]);
                            let mut w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                            let sum = w[0] + w[1] + w[2] + w[3];
                            if sum > 1e-6 {
                                for c in &mut w {
                                    *c /= sum;
                                }
                            } else {
                                w = [1.0, 0.0, 0.0, 0.0];
                            }
                            SkinInfluence {
                                joints: j,
                                weights: w,
                            }
                        })
                        .collect();
                    Some(influences)
                }
                _ => None,
            };

            let morph_targets: Vec<MorphTargetData> = reader
                .read_morph_targets()
                .map(|(pos_d, norm_d, _tan_d)| MorphTargetData {
                    position_deltas: pos_d.map(Iterator::collect).unwrap_or_default(),
                    normal_deltas: norm_d.map(Iterator::collect).unwrap_or_default(),
                })
                .collect();

            let prim_name = if p_idx == 0 {
                mesh_name.clone()
            } else {
                format!("{mesh_name}_prim{p_idx}")
            };

            let out_index = meshes.len();
            meshes.push(LoadedMesh {
                mesh: MeshData::from_vertices_indices(prim_name, vertices, indices),
                skin_influences,
                morph_targets,
                material_index: prim.material().index(),
            });
            prim_indices.push(out_index);
        }

        gltf_mesh_to_primitives.push(prim_indices);
    }

    // Parse nodes.
    let mut nodes = Vec::with_capacity(gltf.nodes().len());
    for node in gltf.nodes() {
        let (t, r, s) = node.transform().decomposed();
        let transform = Transform::from_trs(
            Vec3::from_array(t),
            Quat::from_xyzw(r[0], r[1], r[2], r[3]),
            Vec3::from_array(s),
        );
        let mesh_primitives = node
            .mesh()
            .and_then(|m| gltf_mesh_to_primitives.get(m.index()).cloned())
            .unwrap_or_default();
        nodes.push(GltfNode {
            name: node
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Node_{}", node.index())),
            transform,
            children: node.children().map(|c| c.index()).collect(),
            mesh_primitives,
            skin: node.skin().map(|sk| sk.index()),
        });
    }

    let root_nodes = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .map(|scene| scene.nodes().map(|n| n.index()).collect())
        .unwrap_or_default();

    // Parse skins.
    let mut skins = Vec::with_capacity(gltf.skins().len());
    for skin in gltf.skins() {
        let reader = skin.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let inverse_bind_matrices: Vec<Mat4> = reader
            .read_inverse_bind_matrices()
            .map(|iter| iter.map(|cols| Mat4::from_cols_array_2d(&cols)).collect())
            .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
        skins.push(GltfSkin {
            name: skin
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Skin_{}", skin.index())),
            joints,
            inverse_bind_matrices,
            skeleton_root: skin.skeleton().map(|n| n.index()),
        });
    }

    // Parse animation clips.
    let mut animations = Vec::with_capacity(gltf.animations().len());
    for anim in gltf.animations() {
        let mut channels = Vec::new();
        let mut duration = 0.0_f32;
        for ch in anim.channels() {
            let reader = ch.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
            let Some(inputs) = reader.read_inputs() else {
                continue;
            };
            let timestamps: Vec<f32> = inputs.collect();
            if let Some(&last_t) = timestamps.last() {
                duration = duration.max(last_t);
            }
            let Some(outputs_raw) = reader.read_outputs() else {
                continue;
            };
            let outputs = match outputs_raw {
                gltf::animation::util::ReadOutputs::Translations(it) => {
                    GltfChannelOutputs::Translations(it.map(Vec3::from_array).collect())
                }
                gltf::animation::util::ReadOutputs::Rotations(it) => GltfChannelOutputs::Rotations(
                    it.into_f32()
                        .map(|r| Quat::from_xyzw(r[0], r[1], r[2], r[3]))
                        .collect(),
                ),
                gltf::animation::util::ReadOutputs::Scales(it) => {
                    GltfChannelOutputs::Scales(it.map(Vec3::from_array).collect())
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(it) => {
                    GltfChannelOutputs::MorphWeights(it.into_f32().collect())
                }
            };
            let interpolation = match ch.sampler().interpolation() {
                gltf::animation::Interpolation::Step => GltfInterpolation::Step,
                gltf::animation::Interpolation::Linear => GltfInterpolation::Linear,
                gltf::animation::Interpolation::CubicSpline => GltfInterpolation::CubicSpline,
            };
            channels.push(GltfAnimationChannel {
                target_node: ch.target().node().index(),
                interpolation,
                timestamps,
                outputs,
            });
        }
        animations.push(GltfAnimationClip {
            name: anim
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Animation_{}", anim.index())),
            duration,
            channels,
        });
    }

    Ok(GltfAsset {
        meshes,
        materials,
        textures,
        material_base_color_textures,
        nodes,
        root_nodes,
        skins,
        animations,
    })
}

/// Registers a decoded [`GltfAsset`]'s textures, materials, and meshes once inside `world`
/// and returns a reusable [`GltfTemplate`] for fast, GPU-instanced spawning.
///
/// Any embedded texture descriptors are registered in [`World::textures`] and linked to
/// each material's `base_color_map` automatically. Callers with a GPU renderer can iterate
/// `template.textures.iter().zip(template.asset.textures.iter())` to upload pixel data once.
pub fn register_gltf_template(world: &mut World, asset: GltfAsset) -> Result<GltfTemplate> {
    let mut texture_handles = Vec::with_capacity(asset.textures.len());
    for (tex_asset, _img) in &asset.textures {
        texture_handles.push(world.add_texture(tex_asset.clone())?);
    }

    let mut material_handles = Vec::with_capacity(asset.materials.len());
    for (idx, mat) in asset.materials.iter().enumerate() {
        let mut mat_cloned = mat.clone();
        if let Some(Some(tex_idx)) = asset.material_base_color_textures.get(idx)
            && let Some(&tex_h) = texture_handles.get(*tex_idx)
        {
            mat_cloned.surface.base_color_map = Some(tex_h);
        }
        material_handles.push(world.add_material(mat_cloned)?);
    }

    let needs_default_mat = asset
        .meshes
        .iter()
        .any(|loaded| loaded.material_index.is_none());
    let default_material = if needs_default_mat {
        Some(world.add_material(Material::standard("GltfDefault"))?)
    } else {
        None
    };

    let mut mesh_handles = Vec::with_capacity(asset.meshes.len());
    for loaded in &asset.meshes {
        mesh_handles.push(world.add_mesh(loaded.mesh.clone())?);
    }

    Ok(GltfTemplate {
        asset,
        meshes: mesh_handles,
        materials: material_handles,
        textures: texture_handles,
        default_material,
    })
}

/// Spawns a new scene-graph instance from a pre-registered [`GltfTemplate`].
///
/// Static (non-skinned) meshes reuse the template's exact [`MeshHandle`] and [`MaterialHandle`]
/// so `holo3-render` automatically merges all spawned instances into shared GPU instanced batches.
/// Skinned meshes allocate an independent CPU [`MeshData`] copy per instance so skeletal animation
/// deforms each character independently.
pub fn instantiate_gltf_template(
    world: &mut World,
    root_name: impl Into<String>,
    template: &GltfTemplate,
) -> Result<ImportedGltf> {
    let asset = &template.asset;
    let mut default_mat = template.default_material;

    // Share static mesh handles directly; clone skinned meshes so each character deforms cleanly.
    let mut instance_meshes = Vec::with_capacity(asset.meshes.len());
    for (idx, loaded) in asset.meshes.iter().enumerate() {
        if loaded.skin_influences.is_some() {
            instance_meshes.push(world.add_mesh(loaded.mesh.clone())?);
        } else if let Some(&shared_h) = template.meshes.get(idx) {
            instance_meshes.push(shared_h);
        } else {
            instance_meshes.push(world.add_mesh(loaded.mesh.clone())?);
        }
    }

    let root = world.spawn_node(root_name)?;
    let mut node_handles = Vec::with_capacity(asset.nodes.len());

    for gnode in &asset.nodes {
        let handle = world.spawn_node(gnode.name.clone())?;
        world.set_transform(handle, gnode.transform)?;

        if let Some(&first_prim) = gnode.mesh_primitives.first()
            && let (Some(&mesh_h), Some(loaded)) = (
                instance_meshes.get(first_prim),
                asset.meshes.get(first_prim),
            )
        {
            let mat_h = match loaded
                .material_index
                .and_then(|idx| template.materials.get(idx).copied())
            {
                Some(h) => h,
                None => match default_mat {
                    Some(h) => h,
                    None => {
                        let h = world.add_material(Material::standard("GltfDefault"))?;
                        default_mat = Some(h);
                        h
                    }
                },
            };
            world.set_mesh_attachment(
                handle,
                Some(holo3_world::MeshAttachment::new(mesh_h, mat_h)),
            )?;
        }

        // Additional multi-primitive meshes spawn as child nodes.
        for &extra_prim in gnode.mesh_primitives.iter().skip(1) {
            if let (Some(&mesh_h), Some(loaded)) = (
                instance_meshes.get(extra_prim),
                asset.meshes.get(extra_prim),
            ) {
                let mat_h = match loaded
                    .material_index
                    .and_then(|idx| template.materials.get(idx).copied())
                {
                    Some(h) => h,
                    None => match default_mat {
                        Some(h) => h,
                        None => {
                            let h = world.add_material(Material::standard("GltfDefault"))?;
                            default_mat = Some(h);
                            h
                        }
                    },
                };
                let sub = world.spawn_mesh(
                    format!("{}_prim{extra_prim}", gnode.name),
                    mesh_h,
                    MaterialRef::Master(mat_h),
                    Transform::IDENTITY,
                )?;
                world.set_parent(sub, Some(handle))?;
            }
        }

        node_handles.push(handle);
    }

    // Connect parent-child hierarchy.
    for (parent_idx, gnode) in asset.nodes.iter().enumerate() {
        let Some(&parent_h) = node_handles.get(parent_idx) else {
            continue;
        };
        for &child_idx in &gnode.children {
            if let Some(&child_h) = node_handles.get(child_idx) {
                world.set_parent(child_h, Some(parent_h))?;
            }
        }
    }

    for &root_idx in &asset.root_nodes {
        if let Some(&h) = node_handles.get(root_idx) {
            world.set_parent(h, Some(root))?;
        }
    }

    Ok(ImportedGltf {
        root,
        nodes: node_handles,
        meshes: instance_meshes,
        materials: template.materials.clone(),
    })
}

/// Instantiates a loaded [`GltfAsset`] into a [`World`], preserving hierarchy, transforms,
/// materials, and meshes.
///
/// For spawning multiple copies of the same `.glb` with Automatic GPU Instancing, prefer
/// [`register_gltf_template`] followed by [`instantiate_gltf_template`].
pub fn import_gltf_into_world(
    world: &mut World,
    root_name: impl Into<String>,
    asset: &GltfAsset,
) -> Result<ImportedGltf> {
    let template = register_gltf_template(world, asset.clone())?;
    let imported = instantiate_gltf_template(world, root_name, &template)?;
    world.propagate_transforms();
    Ok(imported)
}

/// Builds a valid, spec-compliant binary `.glb` containing a skinned 2-bone tower mesh,
/// a metallic PBR material, a skeleton, and a 2-second animation clip.
///
/// Useful for self-contained tests, CI verification, and offline character demos.
pub fn build_sample_skinned_glb() -> Vec<u8> {
    // Geometry: 2 stacked cubes (lower segment weighted to joint 0, upper weighted to joint 1)
    // 8 vertices (bottom ring y=0, mid ring y=1, top ring y=2 — 12 verts total for clean bend).
    let positions: [[f32; 3]; 12] = [
        // Bottom ring (y = 0.0, joint 0)
        [-0.35, 0.0, -0.35],
        [0.35, 0.0, -0.35],
        [0.35, 0.0, 0.35],
        [-0.35, 0.0, 0.35],
        // Mid ring (y = 1.0, 50% joint 0 + 50% joint 1)
        [-0.30, 1.0, -0.30],
        [0.30, 1.0, -0.30],
        [0.30, 1.0, 0.30],
        [-0.30, 1.0, 0.30],
        // Top ring (y = 2.0, joint 1)
        [-0.22, 2.0, -0.22],
        [0.22, 2.0, -0.22],
        [0.22, 2.0, 0.22],
        [-0.22, 2.0, 0.22],
    ];
    let joints: [[u16; 4]; 12] = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ];
    let weights: [[f32; 4]; 12] = [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    let indices: [u16; 60] = [
        // Lower walls
        0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
        // Upper walls
        4, 8, 9, 4, 9, 5, 5, 9, 10, 5, 10, 6, 6, 10, 11, 6, 11, 7, 7, 11, 8, 7, 8, 4,
        // Top cap & bottom cap
        8, 11, 10, 8, 10, 9, 0, 1, 2, 0, 2, 3,
    ];

    // Inverse bind matrices for joint 0 (origin) and joint 1 (y = 1.0)
    let ibm0 = Mat4::IDENTITY.to_cols_array();
    let ibm1 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)).to_cols_array();

    // Animation keyframes: 3 timestamps (0.0s, 1.0s, 2.0s), upper joint tilts +/- 35 deg around Z
    let times: [f32; 3] = [0.0, 1.0, 2.0];
    let q0 = Quat::from_rotation_z(-0.55).to_array();
    let q1 = Quat::from_rotation_z(0.55).to_array();
    let q2 = Quat::from_rotation_z(-0.55).to_array();

    let mut bin: Vec<u8> = Vec::new();
    let pad4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };

    // 0: positions (12 * 12 = 144 bytes)
    let pos_off = bin.len();
    for p in positions {
        for f in p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    // 1: joints (12 * 8 = 96 bytes)
    pad4(&mut bin);
    let jnt_off = bin.len();
    for j in joints {
        for u in j {
            bin.extend_from_slice(&u.to_le_bytes());
        }
    }
    let jnt_len = bin.len() - jnt_off;

    // 2: weights (12 * 16 = 192 bytes)
    pad4(&mut bin);
    let wgt_off = bin.len();
    for w in weights {
        for f in w {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let wgt_len = bin.len() - wgt_off;

    // 3: indices (60 * 2 = 120 bytes)
    pad4(&mut bin);
    let idx_off = bin.len();
    for i in indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;

    // 4: inverse bind matrices (2 * 64 = 128 bytes)
    pad4(&mut bin);
    let ibm_off = bin.len();
    for f in ibm0.into_iter().chain(ibm1) {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let ibm_len = bin.len() - ibm_off;

    // 5: animation times (3 * 4 = 12 bytes)
    pad4(&mut bin);
    let time_off = bin.len();
    for t in times {
        bin.extend_from_slice(&t.to_le_bytes());
    }
    let time_len = bin.len() - time_off;

    // 6: animation rotations (3 * 16 = 48 bytes)
    pad4(&mut bin);
    let rot_off = bin.len();
    for q in [q0, q1, q2] {
        for f in q {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let rot_len = bin.len() - rot_off;
    pad4(&mut bin);

    let bin_total = bin.len();
    let json_str = format!(
        r#"{{
  "asset": {{ "version": "2.0", "generator": "3Holo Procedural GLB Builder" }},
  "scene": 0,
  "scenes": [{{ "nodes": [0, 1] }}],
  "nodes": [
    {{ "name": "SkinnedTower", "mesh": 0, "skin": 0 }},
    {{ "name": "RootBone", "children": [2], "translation": [0.0, 0.0, 0.0] }},
    {{ "name": "UpperBone", "translation": [0.0, 1.0, 0.0] }}
  ],
  "skins": [
    {{ "name": "TowerRig", "inverseBindMatrices": 4, "joints": [1, 2], "skeleton": 1 }}
  ],
  "materials": [
    {{
      "name": "CyberGold",
      "pbrMetallicRoughness": {{
        "baseColorFactor": [0.95, 0.72, 0.25, 1.0],
        "metallicFactor": 0.85,
        "roughnessFactor": 0.25
      }}
    }}
  ],
  "meshes": [
    {{
      "name": "TowerMesh",
      "primitives": [{{
        "attributes": {{ "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }},
        "indices": 3,
        "material": 0
      }}]
    }}
  ],
  "animations": [
    {{
      "name": "Sway",
      "samplers": [{{ "input": 5, "output": 6, "interpolation": "LINEAR" }}],
      "channels": [{{ "sampler": 0, "target": {{ "node": 2, "path": "rotation" }} }}]
    }}
  ],
  "buffers": [{{ "byteLength": {bin_total} }}],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {jnt_off}, "byteLength": {jnt_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {wgt_off}, "byteLength": {wgt_len}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {idx_off}, "byteLength": {idx_len}, "target": 34963 }},
    {{ "buffer": 0, "byteOffset": {ibm_off}, "byteLength": {ibm_len} }},
    {{ "buffer": 0, "byteOffset": {time_off}, "byteLength": {time_len} }},
    {{ "buffer": 0, "byteOffset": {rot_off}, "byteLength": {rot_len} }}
  ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": 12, "type": "VEC3", "min": [-0.35, 0.0, -0.35], "max": [0.35, 2.0, 0.35] }},
    {{ "bufferView": 1, "componentType": 5123, "count": 12, "type": "VEC4" }},
    {{ "bufferView": 2, "componentType": 5126, "count": 12, "type": "VEC4" }},
    {{ "bufferView": 3, "componentType": 5123, "count": 60, "type": "SCALAR" }},
    {{ "bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4" }},
    {{ "bufferView": 5, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [2.0] }},
    {{ "bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC4" }}
  ]
}}"#
    );

    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_length = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_length);
    // GLB Header
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2_u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_length as u32).to_le_bytes());
    // JSON Chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // BIN Chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    glb
}

fn decode_data_uri(uri: &str) -> Result<Vec<u8>> {
    if let Some((_, payload)) = uri.split_once(";base64,") {
        base64::engine::general_purpose::STANDARD
            .decode(payload)
            .map_err(|e| HoloError::Serialization(format!("invalid base64 glTF data URI: {e}")))
    } else {
        Err(HoloError::Serialization(format!(
            "external URI `{uri}` requires async AssetSource loading (pass embedded GLB/data URI to load_gltf_bytes)"
        )))
    }
}
