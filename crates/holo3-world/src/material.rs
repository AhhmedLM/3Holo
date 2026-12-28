//! Physical PBR material IR, UE5-style Material Instances, and composable Shader Node Graph IR.
//!
//! All material definitions in `holo3-world` are GPU-agnostic intermediate representations.
//! `holo3-render` lowers these into optimized WGSL for WebGL2 (Tier 0), WebGPU (Tier 1), and
//! Native Desktop (Tier 2), while [`MaterialInstance`] parameter overrides never trigger shader
//! recompilation.

use holo3_core::Handle;
use serde::{Deserialize, Serialize};

/// Texture color space interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextureColorSpace {
    /// sRGB-encoded color textures (albedo, emissive, sheen color).
    Srgb,
    /// Linear data textures (normal maps, metallic-roughness, occlusion, HDR/EXR).
    Linear,
}

/// Texture filtering and wrap configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextureAddressMode {
    /// Tile texture coordinates seamlessly.
    Repeat,
    /// Clamp texture coordinates to `[0, 1]`.
    ClampToEdge,
    /// Mirror texture coordinates on alternate tiles.
    MirrorRepeat,
}

/// CPU-side logical texture asset descriptor stored in `World`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureAsset {
    /// Human-readable asset name or URI (e.g., `"textures/brick_albedo.ktx2"`).
    pub uri: String,
    /// Color space for GPU upload.
    pub color_space: TextureColorSpace,
    /// Horizontal wrap mode.
    pub address_u: TextureAddressMode,
    /// Vertical wrap mode.
    pub address_v: TextureAddressMode,
    /// Whether mipmaps should be generated if not embedded.
    pub generate_mipmaps: bool,
}

impl TextureAsset {
    /// Creates an sRGB repeating texture reference (ideal for albedo / base color).
    pub fn srgb(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            color_space: TextureColorSpace::Srgb,
            address_u: TextureAddressMode::Repeat,
            address_v: TextureAddressMode::Repeat,
            generate_mipmaps: true,
        }
    }

    /// Creates a linear repeating texture reference (ideal for normal / roughness / AO maps).
    pub fn linear(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            color_space: TextureColorSpace::Linear,
            address_u: TextureAddressMode::Repeat,
            address_v: TextureAddressMode::Repeat,
            generate_mipmaps: true,
        }
    }
}

/// Strongly typed handle to a [`TextureAsset`].
pub type TextureHandle = Handle<TextureAsset>;

/// Transparency / alpha blending mode.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum AlphaMode {
    /// Fully opaque (alpha ignored; writes depth).
    #[default]
    Opaque,
    /// Alpha-tested cutout discarding fragments with `alpha < cutoff`.
    Mask {
        /// Discard threshold in `[0.0, 1.0]` (glTF default `0.5`).
        cutoff: f32,
    },
    /// Standard premultiplied / straight alpha blending (sorted back-to-front).
    Blend,
}

/// High-level shading model selector (UE5 Shading Model & Three.js Physical parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ShadingModel {
    /// Full physically based Metallic-Roughness BRDF (multi-scattering GGX).
    #[default]
    PhysicalPbr,
    /// Emissive / unlit shading unaffected by scene lighting.
    Unlit,
    /// PBR + secondary clearcoat specular lobe (car paint, lacquered wood).
    ClearCoat,
    /// PBR + glass/water optical transmission and refraction.
    Transmission,
    /// PBR + subsurface scattering approximation (skin, wax, foliage).
    Subsurface,
}

/// Full physically based surface parameters covering glTF 2.0 + KHR extensions + UE5 PBR.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PbrSurface {
    /// Linear base color `[r, g, b, a]`.
    pub base_color: [f32; 4],
    /// Metallic factor in `[0.0, 1.0]`.
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]`.
    pub roughness: f32,
    /// Linear emissive radiance `[r, g, b]`.
    pub emissive: [f32; 3],
    /// HDR emissive intensity multiplier (drives Bloom).
    pub emissive_strength: f32,
    /// Tangent-space normal map scale.
    pub normal_scale: f32,
    /// Ambient occlusion texture strength in `[0.0, 1.0]`.
    pub occlusion_strength: f32,
    /// Index of refraction (`1.5` default for dielectrics, `1.33` for water).
    pub ior: f32,
    /// Clearcoat layer weight `[0.0, 1.0]`.
    pub clearcoat: f32,
    /// Clearcoat roughness `[0.04, 1.0]`.
    pub clearcoat_roughness: f32,
    /// Grazing-angle fabric sheen tint `[r, g, b]`.
    pub sheen_color: [f32; 3],
    /// Fabric sheen roughness `[0.04, 1.0]`.
    pub sheen_roughness: f32,
    /// Optical transmission weight `[0.0, 1.0]` for glass/liquids.
    pub transmission: f32,
    /// Volume thickness in meters for transmission refraction.
    pub thickness: f32,
    /// Volume absorption color `[r, g, b]`.
    pub attenuation_color: [f32; 3],
    /// Distance in meters at which transmitted light attenuates to `attenuation_color`.
    pub attenuation_distance: f32,
    /// Subsurface scatter tint `[r, g, b]`.
    pub subsurface_color: [f32; 3],
    /// Subsurface scattering radius in meters.
    pub subsurface_radius: f32,
    /// Brushed-metal specular anisotropy strength `[-1.0, 1.0]`.
    pub anisotropy: f32,
    /// Anisotropy tangent rotation in radians.
    pub anisotropy_rotation: f32,
    /// Optional base color (albedo) texture.
    pub base_color_map: Option<TextureHandle>,
    /// Optional packed metallic (B) + roughness (G) texture (glTF convention).
    pub metallic_roughness_map: Option<TextureHandle>,
    /// Optional tangent-space normal map.
    pub normal_map: Option<TextureHandle>,
    /// Optional ambient occlusion texture (R channel).
    pub occlusion_map: Option<TextureHandle>,
    /// Optional emissive color texture.
    pub emissive_map: Option<TextureHandle>,
    /// Optional clearcoat weight/roughness texture.
    pub clearcoat_map: Option<TextureHandle>,
    /// Optional transmission weight texture.
    pub transmission_map: Option<TextureHandle>,
}

impl Default for PbrSurface {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            ior: 1.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.5,
            transmission: 0.0,
            thickness: 0.0,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: 1_000.0,
            subsurface_color: [1.0, 0.2, 0.1],
            subsurface_radius: 0.0,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            base_color_map: None,
            metallic_roughness_map: None,
            normal_map: None,
            occlusion_map: None,
            emissive_map: None,
            clearcoat_map: None,
            transmission_map: None,
        }
    }
}

/// Composable node expression inside a [`MaterialGraph`] (TSL / UE5 Material Graph IR).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShaderNode {
    /// Constant float scalar.
    Scalar(f32),
    /// Constant 3-component vector / RGB color.
    Vec3([f32; 3]),
    /// Constant 4-component vector / RGBA color.
    Vec4([f32; 4]),
    /// Primary mesh UV coordinate (`vec2<f32>`).
    Uv0,
    /// Fragment world-space position (`vec3<f32>`).
    WorldPosition,
    /// Fragment world-space normal (`vec3<f32>`).
    WorldNormal,
    /// Elapsed simulation time in seconds (`f32`).
    Time,
    /// Samples a texture handle at the UV expression produced by node `uv_node`.
    SampleTexture {
        /// Logical texture slot index.
        texture: TextureHandle,
        /// Index of the UV node inside [`MaterialGraph::nodes`].
        uv_node: u32,
    },
    /// Element-wise addition of two node outputs.
    Add(u32, u32),
    /// Element-wise multiplication of two node outputs.
    Multiply(u32, u32),
    /// Linear interpolation `mix(a, b, t)`.
    Lerp {
        /// Start value node index.
        a: u32,
        /// End value node index.
        b: u32,
        /// Blend factor node index.
        t: u32,
    },
    /// View-dependent Fresnel grazing factor `pow(1.0 - max(dot(N, V), 0.0), power)`.
    Fresnel {
        /// Exponent controlling grazing falloff sharpness.
        power: f32,
    },
    /// Sine wave oscillator `sin(input)`.
    Sin(u32),
}

/// Directed acyclic shader node graph lowered into WGSL by `holo3-render`'s Shader Composer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MaterialGraph {
    /// Flat arena of shader expression nodes (topologically referenced by index).
    pub nodes: Vec<ShaderNode>,
    /// Optional node driving base color output.
    pub base_color_output: Option<u32>,
    /// Optional node driving roughness output.
    pub roughness_output: Option<u32>,
    /// Optional node driving metallic output.
    pub metallic_output: Option<u32>,
    /// Optional node driving emissive output.
    pub emissive_output: Option<u32>,
}

impl MaterialGraph {
    /// Appends a [`ShaderNode`] and returns its index for wiring downstream nodes.
    pub fn push(&mut self, node: ShaderNode) -> u32 {
        let idx = self.nodes.len() as u32;
        self.nodes.push(node);
        idx
    }
}

/// Master material asset (equivalent to a UE5 Master Material or Three.js Material).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    /// Human-readable material name (shown in 3Holo Studio).
    pub name: String,
    /// Shading model determining BRDF pipeline specialization.
    pub shading_model: ShadingModel,
    /// Default physical surface parameters.
    pub surface: PbrSurface,
    /// Alpha / transparency mode.
    pub alpha_mode: AlphaMode,
    /// When `true`, disables backface culling.
    pub double_sided: bool,
    /// Optional composable node graph compiled by the Shader Composer.
    pub graph: Option<MaterialGraph>,
    /// Optional raw WGSL surface override hook for advanced shader authors.
    pub custom_wgsl_hook: Option<String>,
    /// Monotonic revision incremented on structural edits for GPU pipeline caching.
    pub revision: u64,
}

impl Default for Material {
    fn default() -> Self {
        Self::standard("DefaultMaterial")
    }
}

impl Material {
    /// Creates a standard physical PBR material with sensible defaults.
    pub fn standard(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            shading_model: ShadingModel::PhysicalPbr,
            surface: PbrSurface::default(),
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            graph: None,
            custom_wgsl_hook: None,
            revision: 1,
        }
    }

    /// Creates a metallic-roughness PBR material with explicit color, metallic, and roughness.
    pub fn pbr(
        name: impl Into<String>,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
    ) -> Self {
        let mut mat = Self::standard(name);
        mat.surface.base_color = base_color;
        mat.surface.metallic = metallic.clamp(0.0, 1.0);
        mat.surface.roughness = roughness.clamp(0.04, 1.0);
        mat
    }

    /// Creates an optical glass / refractive material preset.
    pub fn glass(name: impl Into<String>, tint: [f32; 3], ior: f32, roughness: f32) -> Self {
        let mut mat = Self::standard(name);
        mat.shading_model = ShadingModel::Transmission;
        mat.surface.base_color = [tint[0], tint[1], tint[2], 1.0];
        mat.surface.metallic = 0.0;
        mat.surface.roughness = roughness.clamp(0.04, 1.0);
        mat.surface.ior = ior.clamp(1.0, 2.5);
        mat.surface.transmission = 1.0;
        mat.surface.thickness = 0.25;
        mat
    }

    /// Creates a lacquered clearcoat material preset (e.g., automotive paint).
    pub fn clearcoat(
        name: impl Into<String>,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
        clearcoat: f32,
    ) -> Self {
        let mut mat = Self::pbr(name, base_color, metallic, roughness);
        mat.shading_model = ShadingModel::ClearCoat;
        mat.surface.clearcoat = clearcoat.clamp(0.0, 1.0);
        mat.surface.clearcoat_roughness = 0.06;
        mat
    }

    /// Marks the material modified by bumping its revision counter.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
}

/// Strongly typed handle to a master [`Material`].
pub type MaterialHandle = Handle<Material>;

/// Lightweight parameter overrides applied on top of a master [`Material`] with zero recompilation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MaterialOverrides {
    /// Optional base color override `[r, g, b, a]`.
    pub base_color: Option<[f32; 4]>,
    /// Optional metallic override.
    pub metallic: Option<f32>,
    /// Optional roughness override.
    pub roughness: Option<f32>,
    /// Optional emissive color override.
    pub emissive: Option<[f32; 3]>,
    /// Optional emissive strength override.
    pub emissive_strength: Option<f32>,
    /// Optional clearcoat weight override.
    pub clearcoat: Option<f32>,
    /// Optional transmission weight override.
    pub transmission: Option<f32>,
    /// Optional base color texture override.
    pub base_color_map: Option<TextureHandle>,
}

/// UE5-style Material Instance inheriting pipeline & shader state from a parent [`Material`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialInstance {
    /// Human-readable instance name.
    pub name: String,
    /// Parent master material whose compiled shader pipeline is reused.
    pub parent: MaterialHandle,
    /// Scalar, vector, and texture parameter overrides.
    pub overrides: MaterialOverrides,
}

impl MaterialInstance {
    /// Creates a new material instance referencing `parent`.
    pub fn new(name: impl Into<String>, parent: MaterialHandle) -> Self {
        Self {
            name: name.into(),
            parent,
            overrides: MaterialOverrides::default(),
        }
    }

    /// Resolves the effective [`PbrSurface`] by layering `self.overrides` onto `parent.surface`.
    pub fn resolve_surface(&self, parent: &Material) -> PbrSurface {
        let mut surface = parent.surface;
        if let Some(c) = self.overrides.base_color {
            surface.base_color = c;
        }
        if let Some(m) = self.overrides.metallic {
            surface.metallic = m.clamp(0.0, 1.0);
        }
        if let Some(r) = self.overrides.roughness {
            surface.roughness = r.clamp(0.04, 1.0);
        }
        if let Some(e) = self.overrides.emissive {
            surface.emissive = e;
        }
        if let Some(es) = self.overrides.emissive_strength {
            surface.emissive_strength = es.max(0.0);
        }
        if let Some(cc) = self.overrides.clearcoat {
            surface.clearcoat = cc.clamp(0.0, 1.0);
        }
        if let Some(tr) = self.overrides.transmission {
            surface.transmission = tr.clamp(0.0, 1.0);
        }
        if let Some(tex) = self.overrides.base_color_map {
            surface.base_color_map = Some(tex);
        }
        surface
    }
}

/// Strongly typed handle to a [`MaterialInstance`].
pub type MaterialInstanceHandle = Handle<MaterialInstance>;

/// Reference to either a master [`Material`] or a [`MaterialInstance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MaterialRef {
    /// Direct master material reference.
    Master(MaterialHandle),
    /// Inherited material instance reference (zero shader recompilation).
    Instance(MaterialInstanceHandle),
}
