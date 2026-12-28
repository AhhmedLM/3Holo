//! Procedural 3D geometry, image/texture codecs, cross-platform async asset VFS,
//! and full glTF 2.0 / GLB loading for the **3Holo** engine.

pub mod gltf_loader;
pub mod primitives;
pub mod texture;
pub mod vfs;

pub use gltf_loader::{
    GltfAnimationChannel, GltfAnimationClip, GltfAsset, GltfChannelOutputs, GltfInterpolation,
    GltfNode, GltfSkin, GltfTemplate, ImportedGltf, LoadedMesh, MorphTargetData, SkinInfluence,
    build_sample_skinned_glb, import_gltf_into_world, instantiate_gltf_template, load_gltf_bytes,
    register_gltf_template,
};
pub use primitives::{
    box_mesh, compute_smooth_normals, compute_tangents, cylinder_mesh, icosphere_mesh, plane_mesh,
    torus_mesh, uv_sphere_mesh,
};
pub use texture::DecodedImage;
#[cfg(not(target_arch = "wasm32"))]
pub use vfs::FileAssetSource;
#[cfg(target_arch = "wasm32")]
pub use vfs::WebFetchAssetSource;
pub use vfs::{AssetFuture, AssetSource, MemoryAssetSource};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use holo3_core::Vec3;
    use holo3_world::World;

    use super::*;

    #[test]
    fn all_procedural_primitives_have_valid_normals_tangents_and_bounds() {
        let meshes = [
            box_mesh(2.0, 1.0, 3.0),
            plane_mesh(10.0, 10.0, 4, 4),
            uv_sphere_mesh(1.5, 24, 16),
            icosphere_mesh(1.0, 2),
            cylinder_mesh(0.5, 1.0, 2.0, 16),
            torus_mesh(2.0, 0.5, 16, 24),
        ];

        for m in meshes {
            assert!(m.bounds.is_valid(), "invalid bounds for {}", m.name);
            assert!(m.triangle_count() > 0, "zero triangles for {}", m.name);
            let lod0 = m.lod0().unwrap();
            for v in &lod0.vertices {
                let n_len = Vec3::from_array(v.normal).length();
                assert!((n_len - 1.0).abs() < 1e-3, "non-unit normal in {}", m.name);
                let t_len = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]).length();
                assert!((t_len - 1.0).abs() < 1e-3, "non-unit tangent in {}", m.name);
                assert!(v.tangent[3].abs() == 1.0);
            }
        }
    }

    #[test]
    fn sample_skinned_glb_loads_meshes_materials_skeleton_and_animation() {
        let glb = build_sample_skinned_glb();
        let asset = load_gltf_bytes(&glb).unwrap();

        assert_eq!(asset.meshes.len(), 1);
        assert_eq!(asset.materials.len(), 1);
        assert_eq!(asset.materials[0].name, "CyberGold");
        assert_eq!(asset.skins.len(), 1);
        assert_eq!(asset.skins[0].joints.len(), 2);
        assert_eq!(asset.animations.len(), 1);
        assert_eq!(asset.animations[0].name, "Sway");
        assert!((asset.animations[0].duration - 2.0).abs() < 1e-5);
        assert!(asset.meshes[0].skin_influences.is_some());

        let mut world = World::new();
        let imported = import_gltf_into_world(&mut world, "ImportedTower", &asset).unwrap();
        assert_eq!(imported.nodes.len(), 3);
        assert!(world.find_by_name("SkinnedTower").is_some());
        assert!(world.find_by_name("UpperBone").is_some());
    }

    #[test]
    fn procedural_textures_encode_and_decode_png_roundtrip() {
        let grid = DecodedImage::procedural_studio_grid(64, 4);
        let png = DecodedImage::encode_png(grid.width, grid.height, &grid.rgba8).unwrap();
        let decoded = DecodedImage::from_bytes(&png).unwrap();
        assert_eq!(decoded.width, 64);
        assert_eq!(decoded.height, 64);
        assert_eq!(decoded.rgba8, grid.rgba8);
    }
}
