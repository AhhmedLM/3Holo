//! Strictly 16-byte aligned GPU uniform and vertex instance layouts matching WGSL shaders.

use bytemuck::{Pod, Zeroable};

/// Maximum dynamic lights evaluated in the core forward PBR pass (WebGPU + WebGL2 compatible).
pub const MAX_GPU_LIGHTS: usize = 16;

/// Shadow map uniform (`64 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadowUniform {
    /// Orthographic light-space view-projection matrix.
    pub light_view_proj: [[f32; 4]; 4],
}

/// Camera and frame global uniform (`224 bytes`, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CameraUniform {
    /// Camera `projection * view` matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Inverse `view_proj` for skybox ray reconstruction.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Directional shadow light-space matrix.
    pub light_view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = pre-exposure scale.
    pub camera_pos_exposure: [f32; 4],
    /// `x` = elapsed time, `y` = debug view index, `z` = shadow enabled (0/1), `w` = shadow bias.
    pub params: [f32; 4],
}

/// Global sky, IBL, and fog uniform (`96 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EnvironmentUniform {
    /// `rgb` = zenith/solid color, `w` = sky mode (`0` solid, `1` gradient, `2` physical).
    pub zenith_color: [f32; 4],
    /// `rgb` = horizon color, `w` = ambient IBL intensity.
    pub horizon_color: [f32; 4],
    /// `rgb` = ground bounce color, `w` = fog mode (`0` none, `1` linear, `2` exp height).
    pub ground_color: [f32; 4],
    /// `xyz` = unit direction toward primary sun, `w` = turbidity.
    pub sun_dir_turbidity: [f32; 4],
    /// `rgb` = fog color, `w` = fog density or linear start.
    pub fog_color_density: [f32; 4],
    /// `x` = fog end/falloff, `y` = fog base height, `z` = rayleigh scale, `w` = mie scale.
    pub fog_params: [f32; 4],
}

/// Single dynamic light record (`64 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct LightGpu {
    /// `xyz` = world position, `w` = light kind (`0` dir, `1` point, `2` spot, `3` area).
    pub position_type: [f32; 4],
    /// `xyz` = unit forward direction, `w` = attenuation range.
    pub direction_range: [f32; 4],
    /// `rgb` = linear color, `w` = pre-exposed intensity.
    pub color_intensity: [f32; 4],
    /// `x` = cos(inner), `y` = cos(outer), `z` = emitter radius, `w` = cast shadows (0/1).
    pub spot_params: [f32; 4],
}

/// Packed dynamic lights uniform buffer (`1040 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightsUniform {
    /// `x` = active light count (`<= 16`).
    pub count: [u32; 4],
    /// Light array.
    pub lights: [LightGpu; MAX_GPU_LIGHTS],
}

impl Default for LightsUniform {
    fn default() -> Self {
        Self {
            count: [0; 4],
            lights: [LightGpu::default(); MAX_GPU_LIGHTS],
        }
    }
}

/// Post-processing uniform (`48 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostFxUniform {
    /// `xy` = `1/width, 1/height`, `z` = bloom threshold, `w` = bloom intensity.
    pub texel_size: [f32; 4],
    /// `x` = exposure compensation mult, `y` = saturation, `z` = contrast, `w` = tone map mode.
    pub color_params: [f32; 4],
    /// `x` = fxaa enabled, `y` = bloom enabled, `z` = bloom scatter, `w` = debug bypass.
    pub flags: [f32; 4],
}

/// Per-instance vertex buffer element (`112 bytes`) enabling automatic GPU instancing
/// even across `MaterialInstance`s with unique colors, roughness, metallic, clearcoat, and emissive.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct InstanceRaw {
    /// Column-major 4x4 world model matrix.
    pub model: [[f32; 4]; 4],
    /// Effective linear base color `[r, g, b, a]`.
    pub base_color: [f32; 4],
    /// `[metallic, roughness, clearcoat, clearcoat_roughness]`.
    pub pbr_params: [f32; 4],
    /// `[emissive_r, emissive_g, emissive_b, shading_flags]`.
    pub emissive_flags: [f32; 4],
}

impl InstanceRaw {
    /// Vertex buffer layout for `holo3-world`'s 48-byte [`holo3_world::Vertex`] at slot 0.
    pub const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x4,
        3 => Float32x2,
    ];

    /// Vertex buffer layout for per-instance PBR transforms and material overrides at slot 1.
    pub const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
    ];

    /// Vertex buffer layout for shadow pass instancing (model matrix only).
    pub const SHADOW_INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
    ];

    /// Returns the `wgpu::VertexBufferLayout` for mesh vertices.
    pub const fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<holo3_world::Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::VERTEX_ATTRIBUTES,
        }
    }

    /// Returns the `wgpu::VertexBufferLayout` for PBR instances.
    pub const fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::INSTANCE_ATTRIBUTES,
        }
    }

    /// Returns the `wgpu::VertexBufferLayout` for shadow-pass instances.
    pub const fn shadow_instance_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::SHADOW_INSTANCE_ATTRIBUTES,
        }
    }
}

/// GPU particle record (`48 bytes`) shared between Compute Shader and Instanced Billboard rendering.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ParticleGpu {
    /// `xyz` = world position, `w` = normalized age in `[0, 1]`.
    pub pos_age: [f32; 4],
    /// `xyz` = velocity, `w` = billboard radius.
    pub vel_size: [f32; 4],
    /// `rgb` = HDR emissive color, `w` = lifetime seconds.
    pub color_life: [f32; 4],
}

impl ParticleGpu {
    /// Instance attribute layout for particle rendering.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x4,
        1 => Float32x4,
        2 => Float32x4,
    ];

    /// Vertex buffer layout for instanced particle billboards.
    pub const fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// Compute shader simulation parameters (`48 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ParticleSimParams {
    /// `xyz` = emitter origin, `w` = delta seconds.
    pub emitter_dt: [f32; 4],
    /// `xyz` = gravity acceleration, `w` = elapsed seconds.
    pub gravity_time: [f32; 4],
    /// `x` = total particle count.
    pub counts: [u32; 4],
}
