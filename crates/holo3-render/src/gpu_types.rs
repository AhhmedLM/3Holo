//! Strictly 16-byte aligned GPU uniform and vertex instance layouts matching WGSL shaders.

use bytemuck::{Pod, Zeroable};

/// Maximum dynamic lights evaluated via Tiled Forward+ shading (WebGPU + WebGL2 16 KB UBO compatible:
/// `16 + 255 * 64 = 16,336 <= 16,384` bytes).
pub const MAX_GPU_LIGHTS: usize = 255;

/// Horizontal screen tile count for Tiled Forward+ light culling.
pub const LIGHT_TILE_X: usize = 16;

/// Vertical screen tile count for Tiled Forward+ light culling.
pub const LIGHT_TILE_Y: usize = 16;

/// Total screen tiles (`16 * 16 = 256`).
pub const LIGHT_TILE_COUNT: usize = LIGHT_TILE_X * LIGHT_TILE_Y;

/// Number of `vec4<u32>` bitmask chunks per tile (`2 * 128 = 256` light bits per tile).
pub const LIGHT_TILE_VEC4S_PER_TILE: usize = 2;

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

/// Packed dynamic lights uniform buffer (`16,336 bytes`, fits inside WebGL2's 16 KB UBO cap).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightsUniform {
    /// `x` = active light count (`<= 255`), `y` = tile_x (`16`), `z` = tile_y (`16`),
    /// `w` = active 32-bit bitmask words `(count + 31) / 32`.
    pub count: [u32; 4],
    /// Light array.
    pub lights: [LightGpu; MAX_GPU_LIGHTS],
}

impl Default for LightsUniform {
    fn default() -> Self {
        Self {
            count: [0, LIGHT_TILE_X as u32, LIGHT_TILE_Y as u32, 0],
            lights: [LightGpu::default(); MAX_GPU_LIGHTS],
        }
    }
}

/// Screen-space Tiled Forward+ 256-bit light visibility bitmask grid (`8,208 bytes`, WebGL2 compatible).
///
/// Each of the `16 x 16 = 256` screen tiles stores 2 `vec4<u32>` words (256 bits), where bit `i`
/// indicates whether `LightsUniform::lights[i]` overlaps that screen tile.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightTileGridUniform {
    /// `[1/width, 1/height, tile_grid_x, tile_grid_y]`.
    pub screen_info: [f32; 4],
    /// Packed 256-bit masks: tile `t` occupies `masks[t * 2]` (lights `0..128`) and
    /// `masks[t * 2 + 1]` (lights `128..255`).
    pub masks: [[u32; 4]; LIGHT_TILE_COUNT * LIGHT_TILE_VEC4S_PER_TILE],
}

impl Default for LightTileGridUniform {
    fn default() -> Self {
        Self {
            screen_info: [1.0, 1.0, LIGHT_TILE_X as f32, LIGHT_TILE_Y as f32],
            masks: [[0; 4]; LIGHT_TILE_COUNT * LIGHT_TILE_VEC4S_PER_TILE],
        }
    }
}

impl LightTileGridUniform {
    /// Clears all tile bitmasks and updates inverse viewport dimensions.
    #[inline]
    pub fn reset(&mut self, width: u32, height: u32) {
        self.screen_info = [
            1.0 / width.max(1) as f32,
            1.0 / height.max(1) as f32,
            LIGHT_TILE_X as f32,
            LIGHT_TILE_Y as f32,
        ];
        self.masks.fill([0; 4]);
    }

    /// Sets bit `light_idx` (`0..255`) for tile `(tx, ty)`.
    #[inline]
    pub fn set_light_in_tile(&mut self, tx: usize, ty: usize, light_idx: usize) {
        if tx >= LIGHT_TILE_X || ty >= LIGHT_TILE_Y || light_idx >= MAX_GPU_LIGHTS {
            return;
        }
        let tile_idx = ty * LIGHT_TILE_X + tx;
        let vec_idx = tile_idx * LIGHT_TILE_VEC4S_PER_TILE + (light_idx >> 7);
        let lane = (light_idx >> 5) & 3;
        let bit = 1_u32 << (light_idx & 31);
        self.masks[vec_idx][lane] |= bit;
    }

    /// Sets bit `light_idx` (`0..255`) across every tile in the grid (used for directional or near-plane lights).
    #[inline]
    pub fn set_light_all_tiles(&mut self, light_idx: usize) {
        if light_idx >= MAX_GPU_LIGHTS {
            return;
        }
        let vec_off = light_idx >> 7;
        let lane = (light_idx >> 5) & 3;
        let bit = 1_u32 << (light_idx & 31);
        for tile_idx in 0..LIGHT_TILE_COUNT {
            self.masks[tile_idx * LIGHT_TILE_VEC4S_PER_TILE + vec_off][lane] |= bit;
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
