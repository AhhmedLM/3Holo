//! Explicit Render Dependency Graph (RDG), Capability Tiers (0/1/2), Debug Buffer Views,
//! and real-time frame telemetry for 3Holo Studio.

use serde::{Deserialize, Serialize};

/// Hardware / backend scalability tier automatically detected from the `wgpu::Adapter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapabilityTier {
    /// Tier 0: WebGL2 / OpenGL ES downlevel compatibility baseline (CPU particles, PCF shadows, PBR, PostFX).
    Tier0WebGl2,
    /// Tier 1: Modern WebGPU (unlocks Compute Shaders, 100k+ GPU Particles, HDR FP16 pipeline).
    Tier1WebGpu,
    /// Tier 2: Native Desktop Vulkan / Metal / DX12 (full compute + high-throughput native driver).
    Tier2Native,
}

impl CapabilityTier {
    /// Determines the active capability tier from a `wgpu::Adapter`.
    pub fn detect(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        let downlevel = adapter.get_downlevel_capabilities();
        let has_compute = downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS);

        match info.backend {
            wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 if has_compute => {
                Self::Tier2Native
            }
            wgpu::Backend::BrowserWebGpu if has_compute => Self::Tier1WebGpu,
            _ => Self::Tier0WebGl2,
        }
    }

    /// Returns `true` if GPU Compute Shaders are supported on this tier.
    #[inline]
    pub const fn supports_compute(self) -> bool {
        matches!(self, Self::Tier1WebGpu | Self::Tier2Native)
    }

    /// Human-readable tier label for 3Holo Studio telemetry.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tier0WebGl2 => "Tier 0 (WebGL2 Compatibility)",
            Self::Tier1WebGpu => "Tier 1 (WebGPU Modern)",
            Self::Tier2Native => "Tier 2 (Native Vulkan/Metal/DX12)",
        }
    }
}

/// UE5-style viewport debug buffer visualizations (switchable live in 3Holo Studio).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u32)]
pub enum DebugView {
    /// Final physically lit HDR + PostFX image.
    #[default]
    Lit = 0,
    /// World-space surface normals mapped to `[0, 1]` RGB.
    Normals = 1,
    /// Perceptual surface roughness grayscale map.
    Roughness = 2,
    /// Surface metallic factor grayscale map.
    Metallic = 3,
    /// Unlit linear base color (albedo).
    Albedo = 4,
    /// Visualized view-space depth gradient.
    Depth = 5,
    /// UV coordinates + procedural checkerboard overlay.
    Uv = 6,
}

impl DebugView {
    /// Converts an integer code (`0..=6`) from JS/WASM or hotkeys into a [`DebugView`].
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Normals,
            2 => Self::Roughness,
            3 => Self::Metallic,
            4 => Self::Albedo,
            5 => Self::Depth,
            6 => Self::Uv,
            _ => Self::Lit,
        }
    }
}

/// Logical pass stage inside the 3Holo Render Dependency Graph (RDG).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RenderPassKind {
    /// GPU Compute particle simulation pass (Tier 1/2).
    ParticleCompute,
    /// Instanced directional shadow depth map generation.
    ShadowMap,
    /// Procedural Physical Atmosphere / Gradient / Solid sky dome.
    Skybox,
    /// Main HDR instanced physical PBR geometry pass.
    OpaquePbr,
    /// Additive luminous billboard particle pass.
    Particles,
    /// Half-resolution HDR bright-pass extraction & Kawase blur.
    Bloom,
    /// Final FXAA + Bloom composite + AgX/ACES/Reinhard tone mapping + sRGB output.
    PostProcessComposite,
}

/// Descriptor of an executed render graph pass for inspection and profiling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutedPass {
    /// Logical pass kind.
    pub kind: RenderPassKind,
    /// Human-readable pass label.
    pub name: String,
    /// Number of draw or dispatch calls issued in this pass.
    pub calls: u32,
}

/// Lightweight Render Dependency Graph tracking active passes and ordering per frame.
#[derive(Debug, Clone, Default)]
pub struct RenderGraph {
    passes: Vec<ExecutedPass>,
}

impl RenderGraph {
    /// Clears previous frame pass records while retaining heap capacity.
    pub fn begin_frame(&mut self) {
        self.passes.clear();
    }

    /// Records a pass executed during the current frame.
    pub fn record_pass(&mut self, kind: RenderPassKind, name: &str, calls: u32) {
        self.passes.push(ExecutedPass {
            kind,
            name: name.to_owned(),
            calls,
        });
    }

    /// Returns the ordered list of executed passes for the last frame.
    pub fn passes(&self) -> &[ExecutedPass] {
        &self.passes
    }
}

/// Per-frame rendering telemetry exposed to applications and 3Holo Studio.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameStats {
    /// Active hardware scalability tier.
    pub tier: CapabilityTier,
    /// Active GPU adapter name (e.g., `"llvmpipe"`, `"Apple M3"`, `"WebGPU"`).
    pub adapter_name: String,
    /// Total draw calls issued across shadow, skybox, PBR, particles, and PostFX passes.
    pub draw_calls: u32,
    /// Total instanced PBR batches (compare against `visible_instances` to verify instancing savings!).
    pub instanced_batches: u32,
    /// Total visible mesh instances submitted after frustum culling.
    pub visible_instances: u32,
    /// Total triangles submitted in the PBR pass.
    pub triangles: u64,
    /// Number of active GPU/CPU particles rendered.
    pub particle_count: u32,
    /// Number of active dynamic lights uploaded.
    pub active_lights: u32,
    /// Ordered render graph passes executed this frame.
    pub passes: Vec<ExecutedPass>,
}

impl Default for FrameStats {
    fn default() -> Self {
        Self {
            tier: CapabilityTier::Tier0WebGl2,
            adapter_name: String::new(),
            draw_calls: 0,
            instanced_batches: 0,
            visible_instances: 0,
            triangles: 0,
            particle_count: 0,
            active_lights: 0,
            passes: Vec::new(),
        }
    }
}
