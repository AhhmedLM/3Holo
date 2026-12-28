//! Core `wgpu` Render Graph Renderer supporting Headless Offscreen PNG output,
//! Native Desktop surfaces, and WebGPU/WebGL2 browser canvases.

use std::collections::HashMap;

use holo3_assets::DecodedImage;
use holo3_core::{Aabb, HoloError, Mat4, Result, Vec3};
use holo3_world::{
    AntiAliasing, FogSettings, LightKind, MeshHandle, NodeHandle, ShadingModel, SkyMode,
    TextureHandle, ToneMapping, World,
};
use wgpu::util::DeviceExt;

use crate::gpu_types::{
    CameraUniform, EnvironmentUniform, InstanceRaw, LightGpu, LightsUniform, MAX_GPU_LIGHTS,
    PostFxUniform, ShadowUniform,
};
use crate::particles::{GpuParticleSystem, ParticleEmitterConfig};
use crate::render_graph::{CapabilityTier, DebugView, FrameStats, RenderGraph, RenderPassKind};

const SHADOW_MAP_SIZE: u32 = 2048;

struct GpuMesh {
    revision: u64,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct GpuTexture {
    bind_group: wgpu::BindGroup,
}

struct RenderTargets {
    width: u32,
    height: u32,
    hdr_view: wgpu::TextureView,
    bloom_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    postfx_bloom_bg: wgpu::BindGroup,
    postfx_composite_bg: wgpu::BindGroup,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    headless_color: Option<wgpu::Texture>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    headless_view: Option<wgpu::TextureView>,
}

/// High-performance `wgpu` renderer driven by a Render Dependency Graph (RDG).
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    output_format: wgpu::TextureFormat,
    hdr_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    tier: CapabilityTier,
    adapter_name: String,

    // Shared layouts & samplers
    linear_sampler: wgpu::Sampler,
    texture_bgl: wgpu::BindGroupLayout,
    postfx_bgl: wgpu::BindGroupLayout,
    camera_only_bgl: wgpu::BindGroupLayout,

    // Uniform buffers & global bind groups
    shadow_uniform: wgpu::Buffer,
    shadow_bg: wgpu::BindGroup,
    camera_uniform: wgpu::Buffer,
    env_uniform: wgpu::Buffer,
    lights_uniform: wgpu::Buffer,
    postfx_uniform: wgpu::Buffer,
    pbr_global_bg: wgpu::BindGroup,
    sky_global_bg: wgpu::BindGroup,
    camera_only_bg: wgpu::BindGroup,
    default_texture_bg: wgpu::BindGroup,

    // Pipelines
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    pbr_pipeline: wgpu::RenderPipeline,
    bloom_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,

    // Shadow depth target
    shadow_depth_view: wgpu::TextureView,

    // Dynamic viewport targets
    targets: RenderTargets,

    // GPU resource caches (generational handle keyed -> zero leaks)
    mesh_cache: HashMap<MeshHandle, GpuMesh>,
    texture_cache: HashMap<TextureHandle, GpuTexture>,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,

    // Optional GPU Compute particle emitter
    particles: Option<GpuParticleSystem>,

    // Runtime state & telemetry
    render_graph: RenderGraph,
    last_stats: FrameStats,
    debug_view: DebugView,
    elapsed_time: f32,
    visible_scratch: Vec<NodeHandle>,
}

impl Renderer {
    /// Synchronously creates a headless offscreen renderer on native platforms (Vulkan/Metal/DX12).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_headless(width: u32, height: u32) -> Result<Self> {
        pollster::block_on(Self::new_headless_async(width, height))
    }

    /// Asynchronously creates a headless offscreen renderer suitable for PNG rendering and CI smoke tests.
    pub async fn new_headless_async(width: u32, height: u32) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| HoloError::NotFound {
                kind: "GpuAdapter",
                name: "No compatible WebGPU/Vulkan/Metal/DX12/WebGL2 adapter found".to_owned(),
            })?;

        Self::from_adapter(adapter, None, width.max(1), height.max(1)).await
    }

    /// Asynchronously creates a renderer bound to a native window or Web HTML `<canvas>` surface.
    pub async fn new_with_surface_async(
        instance: &wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| HoloError::NotFound {
                kind: "GpuAdapter",
                name: "No GPU adapter compatible with the target surface".to_owned(),
            })?;

        Self::from_adapter(adapter, Some(surface), width.max(1), height.max(1)).await
    }

    async fn from_adapter(
        adapter: wgpu::Adapter,
        surface: Option<wgpu::Surface<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let tier = CapabilityTier::detect(&adapter);
        let adapter_name = adapter.get_info().name;

        let limits = if tier == CapabilityTier::Tier0WebGl2 {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
        } else {
            wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits())
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("3Holo Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| HoloError::Serialization(format!("wgpu request_device failed: {e}")))?;

        let (surface_config, output_format) = if let Some(ref surf) = surface {
            let caps = surf.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| !f.is_srgb())
                .or_else(|| caps.formats.first().copied())
                .unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
            let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
                wgpu::PresentMode::Fifo
            } else {
                caps.present_modes
                    .first()
                    .copied()
                    .unwrap_or(wgpu::PresentMode::Fifo)
            };
            let alpha_mode = caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto);
            let cfg = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width,
                height,
                present_mode,
                desired_maximum_frame_latency: 2,
                alpha_mode,
                view_formats: vec![],
            };
            surf.configure(&device, &cfg);
            (Some(cfg), format)
        } else {
            (None, wgpu::TextureFormat::Rgba8Unorm)
        };

        // Pick HDR FP16 when supported for crisp Bloom & AgX/ACES; fall back to Rgba8Unorm on strict WebGL2.
        let hdr_format = if tier == CapabilityTier::Tier0WebGl2 {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("3Holo Linear Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("3Holo Shadow PCF Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Shadow map depth texture (2048x2048)
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("3Holo Shadow Depth Texture"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_depth_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Uniform buffers
        let shadow_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo Shadow Uniform"),
            contents: bytemuck::bytes_of(&ShadowUniform {
                light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo Camera Uniform"),
            contents: bytemuck::bytes_of(&CameraUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos_exposure: [0.0, 0.0, 5.0, 1.0],
                params: [0.0; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let env_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo Environment Uniform"),
            contents: bytemuck::bytes_of(&EnvironmentUniform {
                zenith_color: [0.08, 0.18, 0.42, 1.0],
                horizon_color: [0.48, 0.62, 0.78, 0.35],
                ground_color: [0.12, 0.11, 0.10, 0.0],
                sun_dir_turbidity: [0.4, 0.8, 0.4, 2.0],
                fog_color_density: [0.5, 0.6, 0.7, 0.0],
                fog_params: [100.0, 0.0, 1.0, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lights_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo Lights Uniform"),
            contents: bytemuck::bytes_of(&LightsUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let postfx_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo PostFX Uniform"),
            contents: bytemuck::bytes_of(&PostFxUniform {
                texel_size: [1.0 / width as f32, 1.0 / height as f32, 1.0, 0.15],
                color_params: [1.0, 1.0, 1.0, 0.0],
                flags: [1.0, 1.0, 0.65, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Bind group layouts
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("3Holo Shadow BGL"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("3Holo Shadow BG"),
            layout: &shadow_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: shadow_uniform.as_entire_binding(),
            }],
        });

        let camera_only_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("3Holo Camera-Only BGL"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let camera_only_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("3Holo Camera-Only BG"),
            layout: &camera_only_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform.as_entire_binding(),
            }],
        });

        let sky_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("3Holo Sky Global BGL"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let sky_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("3Holo Sky Global BG"),
            layout: &sky_global_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: env_uniform.as_entire_binding(),
                },
            ],
        });

        let pbr_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("3Holo PBR Global BGL"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let pbr_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("3Holo PBR Global BG"),
            layout: &pbr_global_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: env_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lights_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&shadow_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("3Holo Albedo Texture BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let postfx_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("3Holo PostFX BGL"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Default 1x1 white fallback albedo texture
        let white_img = DecodedImage {
            width: 1,
            height: 1,
            rgba8: vec![255, 255, 255, 255],
        };
        let default_texture_bg = create_texture_bind_group(
            &device,
            &queue,
            &texture_bgl,
            &linear_sampler,
            &white_img,
            true,
            "3Holo Default White",
        );

        // Compile pipelines
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3Holo Shadow WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow.wgsl").into()),
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3Holo Shadow Pipeline Layout"),
            bind_group_layouts: &[&shadow_bgl],
            push_constant_ranges: &[],
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3Holo Shadow Pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_shadow"),
                buffers: &[
                    InstanceRaw::vertex_layout(),
                    InstanceRaw::shadow_instance_layout(),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sky_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3Holo Sky WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3Holo Sky Pipeline Layout"),
            bind_group_layouts: &[&sky_global_bgl],
            push_constant_ranges: &[],
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3Holo Sky Pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_module,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_module,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let pbr_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3Holo PBR WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pbr.wgsl").into()),
        });
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3Holo PBR Pipeline Layout"),
            bind_group_layouts: &[&pbr_global_bgl, &texture_bgl],
            push_constant_ranges: &[],
        });
        let pbr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3Holo PBR Pipeline"),
            layout: Some(&pbr_pl),
            vertex: wgpu::VertexState {
                module: &pbr_module,
                entry_point: Some("vs_main"),
                buffers: &[InstanceRaw::vertex_layout(), InstanceRaw::instance_layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let postfx_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3Holo PostFX WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/postfx.wgsl").into()),
        });
        let postfx_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3Holo PostFX Pipeline Layout"),
            bind_group_layouts: &[&postfx_bgl],
            push_constant_ranges: &[],
        });
        let bloom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3Holo Bloom Extract Pipeline"),
            layout: Some(&postfx_pl),
            vertex: wgpu::VertexState {
                module: &postfx_module,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &postfx_module,
                entry_point: Some("fs_bloom_extract"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3Holo PostFX Composite Pipeline"),
            layout: Some(&postfx_pl),
            vertex: wgpu::VertexState {
                module: &postfx_module,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &postfx_module,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let targets = build_render_targets(
            &device,
            &postfx_bgl,
            &postfx_uniform,
            &linear_sampler,
            hdr_format,
            depth_format,
            output_format,
            width,
            height,
            surface.is_none(),
        );

        let initial_instance_cap = 256;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("3Holo Instancing Buffer"),
            size: (initial_instance_cap * core::mem::size_of::<InstanceRaw>())
                as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            surface,
            surface_config,
            output_format,
            hdr_format,
            depth_format,
            tier,
            adapter_name: adapter_name.clone(),
            linear_sampler,
            texture_bgl,
            postfx_bgl,
            camera_only_bgl,
            shadow_uniform,
            shadow_bg,
            camera_uniform,
            env_uniform,
            lights_uniform,
            postfx_uniform,
            pbr_global_bg,
            sky_global_bg,
            camera_only_bg,
            default_texture_bg,
            shadow_pipeline,
            sky_pipeline,
            pbr_pipeline,
            bloom_pipeline,
            composite_pipeline,
            shadow_depth_view,
            targets,
            mesh_cache: HashMap::new(),
            texture_cache: HashMap::new(),
            instance_buffer,
            instance_capacity: initial_instance_cap,
            particles: None,
            render_graph: RenderGraph::default(),
            last_stats: FrameStats {
                tier,
                adapter_name,
                ..FrameStats::default()
            },
            debug_view: DebugView::Lit,
            elapsed_time: 0.0,
            visible_scratch: Vec::new(),
        })
    }

    /// Returns the detected hardware scalability tier (`Tier0WebGl2`, `Tier1WebGpu`, or `Tier2Native`).
    #[inline]
    pub const fn capability_tier(&self) -> CapabilityTier {
        self.tier
    }

    /// Returns the active GPU adapter name.
    #[inline]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns current viewport dimensions `(width, height)`.
    #[inline]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    /// Sets the active UE5-style viewport debug buffer visualization.
    #[inline]
    pub fn set_debug_view(&mut self, view: DebugView) {
        self.debug_view = view;
    }

    /// Returns the active [`DebugView`].
    #[inline]
    pub const fn debug_view(&self) -> DebugView {
        self.debug_view
    }

    /// Returns telemetry from the most recently rendered frame.
    #[inline]
    pub fn last_frame_stats(&self) -> &FrameStats {
        &self.last_stats
    }

    /// Enables a GPU Compute (or Tier 0 fallback) particle emitter rendered inside the Render Graph.
    pub fn enable_particles(&mut self, config: ParticleEmitterConfig) {
        self.particles = Some(GpuParticleSystem::new(
            &self.device,
            &self.camera_only_bgl,
            self.hdr_format,
            self.depth_format,
            self.tier,
            config,
        ));
    }

    /// Disables the active particle emitter and frees its GPU buffers immediately.
    pub fn disable_particles(&mut self) {
        self.particles = None;
    }

    /// Uploads a decoded RGBA8 image and binds it to `handle` for PBR sampling.
    pub fn upload_texture(&mut self, handle: TextureHandle, image: &DecodedImage, srgb: bool) {
        let bg = create_texture_bind_group(
            &self.device,
            &self.queue,
            &self.texture_bgl,
            &self.linear_sampler,
            image,
            srgb,
            "3Holo User Texture",
        );
        self.texture_cache
            .insert(handle, GpuTexture { bind_group: bg });
    }

    /// Resizes offscreen HDR/Bloom/Depth targets and reconfigures the presentation surface (if attached).
    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.targets.width && h == self.targets.height {
            return;
        }
        if let (Some(surf), Some(cfg)) = (&self.surface, &mut self.surface_config) {
            cfg.width = w;
            cfg.height = h;
            surf.configure(&self.device, cfg);
        }
        self.targets = build_render_targets(
            &self.device,
            &self.postfx_bgl,
            &self.postfx_uniform,
            &self.linear_sampler,
            self.hdr_format,
            self.depth_format,
            self.output_format,
            w,
            h,
            self.surface.is_none(),
        );
    }

    /// Renders `world` to the bound window or browser canvas surface.
    pub fn render_to_surface(&mut self, world: &mut World, dt: f32) -> Result<()> {
        let Some(surf) = &self.surface else {
            return Err(HoloError::InvalidParameter {
                name: "surface",
                message: "renderer was created in headless mode without a presentation surface"
                    .to_owned(),
            });
        };
        let frame = match surf.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                if let Some(cfg) = &self.surface_config {
                    surf.configure(&self.device, cfg);
                }
                surf.get_current_texture().map_err(|e| {
                    HoloError::Serialization(format!("surface frame acquire failed: {e}"))
                })?
            }
            Err(e) => {
                return Err(HoloError::Serialization(format!(
                    "surface frame acquire failed: {e}"
                )));
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.render_into_view(world, &view, dt)?;
        frame.present();
        Ok(())
    }

    /// Renders `world` offscreen and reads back tightly packed RGBA8 pixels (`width * height * 4`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_to_rgba8(&mut self, world: &mut World, dt: f32) -> Result<Vec<u8>> {
        let Some(target_view) = self.targets.headless_view.take() else {
            return Err(HoloError::InvalidParameter {
                name: "headless_target",
                message: "render_to_rgba8 requires a headless Renderer".to_owned(),
            });
        };
        let render_res = self.render_into_view(world, &target_view, dt);
        self.targets.headless_view = Some(target_view);
        render_res?;

        let Some(ref color_tex) = self.targets.headless_color else {
            return Err(HoloError::InvalidParameter {
                name: "headless_color",
                message: "missing headless color texture".to_owned(),
            });
        };

        let width = self.targets.width;
        let height = self.targets.height;
        let bytes_per_pixel = 4_u32;
        let unpadded_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let readback_size = u64::from(padded_row) * u64::from(height);

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("3Holo Headless Readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("3Holo Readback Encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| HoloError::Serialization(format!("GPU readback channel error: {e}")))?
            .map_err(|e| HoloError::Serialization(format!("GPU buffer map failed: {e}")))?;

        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((unpadded_row * height) as usize);
        for row in 0..height as usize {
            let start = row * padded_row as usize;
            let end = start + unpadded_row as usize;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback.unmap();
        Ok(rgba)
    }

    /// Renders `world` offscreen and encodes the result as PNG bytes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_to_png(&mut self, world: &mut World, dt: f32) -> Result<Vec<u8>> {
        let rgba = self.render_to_rgba8(world, dt)?;
        DecodedImage::encode_png(self.targets.width, self.targets.height, &rgba)
    }

    /// Core Render Graph frame execution writing final output into `output_view`.
    fn render_into_view(
        &mut self,
        world: &mut World,
        output_view: &wgpu::TextureView,
        dt: f32,
    ) -> Result<()> {
        self.elapsed_time += dt.max(0.0);
        self.render_graph.begin_frame();
        world.propagate_transforms();

        // Sync GPU caches and evict freed generational handles (zero leaks!).
        self.sync_mesh_cache(world);
        self.texture_cache
            .retain(|&handle, _| world.textures.contains(handle));

        // Resolve active camera
        let cam_node = world.active_camera.ok_or_else(|| HoloError::NotFound {
            kind: "ActiveCamera",
            name: "world.active_camera".to_owned(),
        })?;
        let mut camera = world
            .camera(cam_node)?
            .copied()
            .ok_or_else(|| HoloError::NotFound {
                kind: "CameraComponent",
                name: "active camera node has no Camera".to_owned(),
            })?;
        let aspect = self.targets.width as f32 / self.targets.height.max(1) as f32;
        camera.projection.set_aspect(aspect);
        let cam_world = world.world_matrix(cam_node)?;
        let cam_pos = cam_world.w_axis.truncate();
        let view_proj = camera.view_projection(cam_world);
        let inv_view_proj = view_proj.inverse();
        let exposure_scale = camera.exposure.exposure_scale();

        // Frustum cull visible renderable nodes
        let mut visible = core::mem::take(&mut self.visible_scratch);
        let frustum = camera.frustum(cam_world);
        world.cull_frustum(&frustum, camera.layers, &mut visible);

        // Build automatic instancing batches sorted by (MeshHandle, TextureHandle)
        let mut draw_items: Vec<(MeshHandle, Option<TextureHandle>, InstanceRaw, bool)> =
            Vec::with_capacity(visible.len());
        let mut scene_bounds = Aabb::EMPTY;

        for &node in &visible {
            let Ok(Some(att)) = world.mesh_attachment(node) else {
                continue;
            };
            let Ok((master_mat, surface)) = world.resolve_material(att.material) else {
                continue;
            };
            let Ok(model) = world.world_matrix(node) else {
                continue;
            };
            if let Ok(wb) = world.world_bounds(node) {
                scene_bounds.expand_aabb(&wb);
            }

            let mut flags = 0_u32;
            if master_mat.shading_model == ShadingModel::Unlit {
                flags |= 1;
            }
            if att.receive_shadows {
                flags |= 2;
            }
            let inst = InstanceRaw {
                model: model.to_cols_array_2d(),
                base_color: surface.base_color,
                pbr_params: [
                    surface.metallic,
                    surface.roughness,
                    surface.clearcoat,
                    surface.clearcoat_roughness,
                ],
                emissive_flags: [
                    surface.emissive[0] * surface.emissive_strength,
                    surface.emissive[1] * surface.emissive_strength,
                    surface.emissive[2] * surface.emissive_strength,
                    flags as f32,
                ],
            };
            draw_items.push((att.mesh, surface.base_color_map, inst, att.cast_shadows));
        }
        self.visible_scratch = visible;

        // Sort so identical (Mesh, Texture) pairs merge into contiguous instanced batches!
        draw_items.sort_by_key(|(mesh_h, tex_h, _, _)| {
            (
                mesh_h.to_u64(),
                tex_h.map_or(0_u64, holo3_core::Handle::to_u64),
            )
        });

        struct Batch {
            mesh: MeshHandle,
            texture: Option<TextureHandle>,
            start: u32,
            end: u32,
        }

        let mut instances: Vec<InstanceRaw> = Vec::with_capacity(draw_items.len());
        let mut batches: Vec<Batch> = Vec::new();
        let mut shadow_instances: Vec<InstanceRaw> = Vec::with_capacity(draw_items.len());
        let mut shadow_batches: Vec<(MeshHandle, u32, u32)> = Vec::new();

        for (mesh_h, tex_h, inst, cast_shadows) in draw_items {
            let idx = instances.len() as u32;
            instances.push(inst);
            if let Some(last) = batches.last_mut()
                && last.mesh == mesh_h
                && last.texture == tex_h
            {
                last.end = idx + 1;
            } else {
                batches.push(Batch {
                    mesh: mesh_h,
                    texture: tex_h,
                    start: idx,
                    end: idx + 1,
                });
            }

            if cast_shadows {
                let s_idx = shadow_instances.len() as u32;
                shadow_instances.push(inst);
                if let Some(last) = shadow_batches.last_mut()
                    && last.0 == mesh_h
                {
                    last.2 = s_idx + 1;
                } else {
                    shadow_batches.push((mesh_h, s_idx, s_idx + 1));
                }
            }
        }

        // Upload combined instance buffer (resize dynamically if needed)
        let needed_instances = instances.len().max(shadow_instances.len()).max(1);
        if needed_instances > self.instance_capacity {
            let new_cap = needed_instances.next_power_of_two();
            self.instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("3Holo Instancing Buffer"),
                size: (new_cap * core::mem::size_of::<InstanceRaw>()) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_capacity = new_cap;
        }
        if !instances.is_empty() {
            self.queue
                .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        }

        // Gather dynamic lights & compute directional shadow matrix
        let mut lights_ubo = LightsUniform::default();
        let mut shadow_light_dir: Option<Vec3> = None;
        let mut shadow_bias = 0.0008_f32;
        let mut sun_dir_for_sky = Vec3::new(0.4, 0.8, 0.4).normalize();

        for (_l_node, l_mat, light) in world.visible_lights() {
            let count = lights_ubo.count[0] as usize;
            if count >= MAX_GPU_LIGHTS {
                break;
            }
            let pos = l_mat.w_axis.truncate();
            let dir = (-l_mat.z_axis.truncate()).normalize_or(Vec3::NEG_Y);
            let color = light.effective_linear_color();

            let gpu_light = match light.kind {
                LightKind::Directional { illuminance, .. } => {
                    sun_dir_for_sky = (-dir).normalize_or(Vec3::Y);
                    if light.shadows.enabled && shadow_light_dir.is_none() {
                        shadow_light_dir = Some(dir);
                        shadow_bias = light.shadows.depth_bias.max(0.0002);
                    }
                    LightGpu {
                        position_type: [pos.x, pos.y, pos.z, 0.0],
                        direction_range: [dir.x, dir.y, dir.z, 1000.0],
                        color_intensity: [
                            color.x,
                            color.y,
                            color.z,
                            illuminance.value() * exposure_scale,
                        ],
                        spot_params: [0.0, 0.0, 0.0, if light.shadows.enabled { 1.0 } else { 0.0 }],
                    }
                }
                LightKind::Point {
                    intensity,
                    radius,
                    range,
                } => LightGpu {
                    position_type: [pos.x, pos.y, pos.z, 1.0],
                    direction_range: [dir.x, dir.y, dir.z, range],
                    color_intensity: [
                        color.x,
                        color.y,
                        color.z,
                        intensity.to_candela_isotropic().value() * exposure_scale,
                    ],
                    spot_params: [0.0, 0.0, radius, 0.0],
                },
                LightKind::Spot {
                    intensity,
                    inner_cone_radians,
                    outer_cone_radians,
                    radius,
                    range,
                } => LightGpu {
                    position_type: [pos.x, pos.y, pos.z, 2.0],
                    direction_range: [dir.x, dir.y, dir.z, range],
                    color_intensity: [
                        color.x,
                        color.y,
                        color.z,
                        intensity.to_candela_hemisphere().value() * exposure_scale,
                    ],
                    spot_params: [
                        inner_cone_radians.cos(),
                        outer_cone_radians.cos(),
                        radius,
                        0.0,
                    ],
                },
                LightKind::Area {
                    intensity,
                    width,
                    height,
                } => LightGpu {
                    position_type: [pos.x, pos.y, pos.z, 3.0],
                    direction_range: [dir.x, dir.y, dir.z, (width + height) * 8.0],
                    color_intensity: [
                        color.x,
                        color.y,
                        color.z,
                        intensity.to_candela_hemisphere().value() * exposure_scale,
                    ],
                    spot_params: [0.0, 0.0, 0.5 * (width + height), 0.0],
                },
            };

            lights_ubo.lights[count] = gpu_light;
            lights_ubo.count[0] += 1;
        }
        self.queue
            .write_buffer(&self.lights_uniform, 0, bytemuck::bytes_of(&lights_ubo));

        // Fit tight directional shadow orthographic frustum around visible scene bounds
        let (shadow_enabled, light_view_proj) = if let Some(l_dir) = shadow_light_dir {
            let center = if scene_bounds.is_valid() {
                scene_bounds.center()
            } else {
                Vec3::ZERO
            };
            let radius = if scene_bounds.is_valid() {
                scene_bounds.half_extents().length().clamp(4.0, 80.0)
            } else {
                12.0
            };
            let eye = center - l_dir * (radius * 2.2);
            let up = if l_dir.y.abs() > 0.95 {
                Vec3::Z
            } else {
                Vec3::Y
            };
            let l_view = holo3_core::math::view::look_at_mat4(eye, center, up);
            let l_proj = holo3_core::math::proj::orthographic(
                -radius,
                radius,
                -radius,
                radius,
                0.1,
                radius * 5.0,
            );
            (true, l_proj * l_view)
        } else {
            (false, Mat4::IDENTITY)
        };

        self.queue.write_buffer(
            &self.shadow_uniform,
            0,
            bytemuck::bytes_of(&ShadowUniform {
                light_view_proj: light_view_proj.to_cols_array_2d(),
            }),
        );

        let cam_ubo = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos_exposure: [cam_pos.x, cam_pos.y, cam_pos.z, exposure_scale],
            params: [
                self.elapsed_time,
                self.debug_view as u32 as f32,
                if shadow_enabled { 1.0 } else { 0.0 },
                shadow_bias,
            ],
        };
        self.queue
            .write_buffer(&self.camera_uniform, 0, bytemuck::bytes_of(&cam_ubo));

        // Upload Environment uniform
        let env_ubo = build_env_uniform(&world.environment, sun_dir_for_sky);
        self.queue
            .write_buffer(&self.env_uniform, 0, bytemuck::bytes_of(&env_ubo));

        // Upload PostFX uniform
        let pp = &world.post_process;
        let tone_mode = match pp.tone_mapping {
            ToneMapping::AgX => 0.0,
            ToneMapping::AcesFilmic => 1.0,
            ToneMapping::Reinhard => 2.0,
            ToneMapping::Linear => 3.0,
        };
        let postfx_ubo = PostFxUniform {
            texel_size: [
                1.0 / self.targets.width as f32,
                1.0 / self.targets.height as f32,
                pp.bloom.threshold,
                pp.bloom.intensity,
            ],
            color_params: [
                2.0_f32.powf(pp.exposure_compensation),
                pp.saturation,
                pp.contrast,
                tone_mode,
            ],
            flags: [
                if pp.anti_aliasing != AntiAliasing::None {
                    1.0
                } else {
                    0.0
                },
                if pp.bloom.enabled { 1.0 } else { 0.0 },
                pp.bloom.scatter,
                if self.debug_view != DebugView::Lit {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        self.queue
            .write_buffer(&self.postfx_uniform, 0, bytemuck::bytes_of(&postfx_ubo));

        // =====================================================================
        // Execute Render Dependency Graph (RDG) Passes
        // =====================================================================
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("3Holo Frame Command Encoder"),
            });

        let mut total_draw_calls = 0_u32;
        let mut total_triangles = 0_u64;

        // Pass 0: GPU Compute Particles (Tier 1/2)
        if let Some(particles) = &mut self.particles {
            let dispatches = particles.step(&self.queue, &mut encoder, dt);
            if dispatches > 0 {
                self.render_graph.record_pass(
                    RenderPassKind::ParticleCompute,
                    "ParticleCompute",
                    dispatches,
                );
            }
        }

        // Pass 1: Instanced Directional Shadow Map
        if shadow_enabled && !batches.is_empty() {
            let mut shadow_calls = 0_u32;
            {
                let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("3Holo Shadow Pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                spass.set_pipeline(&self.shadow_pipeline);
                spass.set_bind_group(0, &self.shadow_bg, &[]);
                spass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                for batch in &batches {
                    if let Some(gpu_mesh) = self.mesh_cache.get(&batch.mesh) {
                        spass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                        spass.set_index_buffer(
                            gpu_mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        spass.draw_indexed(0..gpu_mesh.index_count, 0, batch.start..batch.end);
                        shadow_calls += 1;
                    }
                }
            }
            total_draw_calls += shadow_calls;
            self.render_graph
                .record_pass(RenderPassKind::ShadowMap, "ShadowMap", shadow_calls);
        }

        // Pass 2: Procedural Skybox / Physical Atmosphere
        {
            let mut skypass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3Holo Skybox Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            skypass.set_pipeline(&self.sky_pipeline);
            skypass.set_bind_group(0, &self.sky_global_bg, &[]);
            skypass.draw(0..3, 0..1);
        }
        total_draw_calls += 1;
        self.render_graph
            .record_pass(RenderPassKind::Skybox, "Skybox", 1);

        // Pass 3: Instanced HDR Physical PBR Pass
        let mut pbr_calls = 0_u32;
        {
            let mut pbr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3Holo Opaque PBR Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pbr_pass.set_pipeline(&self.pbr_pipeline);
            pbr_pass.set_bind_group(0, &self.pbr_global_bg, &[]);
            pbr_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));

            for batch in &batches {
                let Some(gpu_mesh) = self.mesh_cache.get(&batch.mesh) else {
                    continue;
                };
                let tex_bg = batch
                    .texture
                    .and_then(|th| self.texture_cache.get(&th))
                    .map_or(&self.default_texture_bg, |gt| &gt.bind_group);
                pbr_pass.set_bind_group(1, tex_bg, &[]);
                pbr_pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                pbr_pass
                    .set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pbr_pass.draw_indexed(0..gpu_mesh.index_count, 0, batch.start..batch.end);

                let count = u64::from(batch.end - batch.start);
                total_triangles += u64::from(gpu_mesh.index_count / 3) * count;
                pbr_calls += 1;
            }
        }
        total_draw_calls += pbr_calls;
        self.render_graph
            .record_pass(RenderPassKind::OpaquePbr, "OpaquePBR", pbr_calls);

        // Pass 4: Additive Glowing Particles Pass (if enabled)
        let particle_count = if let Some(particles) = &self.particles {
            let mut part_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3Holo Particles Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            particles.render(&mut part_pass, &self.camera_only_bg);
            total_draw_calls += 1;
            self.render_graph
                .record_pass(RenderPassKind::Particles, "Particles", 1);
            particles.count()
        } else {
            0
        };

        // Pass 5: Half-Res HDR Bright-Pass Bloom Extraction
        if pp.bloom.enabled && self.debug_view == DebugView::Lit {
            let mut bloom_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3Holo Bloom Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bloom_pass.set_pipeline(&self.bloom_pipeline);
            bloom_pass.set_bind_group(0, &self.targets.postfx_bloom_bg, &[]);
            bloom_pass.draw(0..3, 0..1);
            total_draw_calls += 1;
            self.render_graph
                .record_pass(RenderPassKind::Bloom, "Bloom", 1);
        }

        // Pass 6: Final FXAA + Bloom Composite + AgX/ACES Tone Mapping + sRGB
        {
            let mut comp_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3Holo PostFX Composite Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            comp_pass.set_pipeline(&self.composite_pipeline);
            comp_pass.set_bind_group(0, &self.targets.postfx_composite_bg, &[]);
            comp_pass.draw(0..3, 0..1);
        }
        total_draw_calls += 1;
        self.render_graph
            .record_pass(RenderPassKind::PostProcessComposite, "PostProcess", 1);

        self.queue.submit(Some(encoder.finish()));

        // Update Studio telemetry
        self.last_stats = FrameStats {
            tier: self.tier,
            adapter_name: self.adapter_name.clone(),
            draw_calls: total_draw_calls,
            instanced_batches: batches.len() as u32,
            visible_instances: instances.len() as u32,
            triangles: total_triangles,
            particle_count,
            active_lights: lights_ubo.count[0],
            passes: self.render_graph.passes().to_vec(),
        };

        Ok(())
    }

    fn sync_mesh_cache(&mut self, world: &World) {
        // Reclaim GPU buffers for any mesh handle freed in World (zero GPU memory leaks).
        self.mesh_cache
            .retain(|&handle, _| world.meshes.contains(handle));

        for (handle, mesh) in world.meshes.iter() {
            let needs_upload = match self.mesh_cache.get(&handle) {
                Some(cached) => cached.revision != mesh.revision,
                None => true,
            };
            if needs_upload && let Some(lod0) = mesh.lod0() {
                if lod0.vertices.is_empty() || lod0.indices.is_empty() {
                    continue;
                }
                let vertex_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&mesh.name),
                            contents: bytemuck::cast_slice(&lod0.vertices),
                            usage: wgpu::BufferUsages::VERTEX,
                        });
                let index_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&mesh.name),
                            contents: bytemuck::cast_slice(&lod0.indices),
                            usage: wgpu::BufferUsages::INDEX,
                        });
                self.mesh_cache.insert(
                    handle,
                    GpuMesh {
                        revision: mesh.revision,
                        vertex_buffer,
                        index_buffer,
                        index_count: lod0.indices.len() as u32,
                    },
                );
            }
        }
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_texture_bind_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    image: &DecodedImage,
    srgb: bool,
    label: &str,
) -> wgpu::BindGroup {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let size = wgpu::Extent3d {
        width: image.width.max(1),
        height: image.height.max(1),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &image.rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn build_render_targets(
    device: &wgpu::Device,
    postfx_bgl: &wgpu::BindGroupLayout,
    postfx_uniform: &wgpu::Buffer,
    linear_sampler: &wgpu::Sampler,
    hdr_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    output_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    headless: bool,
) -> RenderTargets {
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("3Holo HDR Color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: hdr_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bloom_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("3Holo Bloom Half-Res"),
        size: wgpu::Extent3d {
            width: (width / 2).max(1),
            height: (height / 2).max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: hdr_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let bloom_view = bloom_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("3Holo Scene Depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: depth_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    // Dummy 1x1 black texture used as binding 2 during bloom extract so hdr_tex isn't bound as both target and sample.
    let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("3Holo PostFX Dummy"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: hdr_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let postfx_bloom_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("3Holo PostFX Bloom BG"),
        layout: postfx_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: postfx_uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&dummy_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    });

    let postfx_composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("3Holo PostFX Composite BG"),
        layout: postfx_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: postfx_uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&bloom_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    });

    let (headless_color, headless_view) = if headless {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("3Holo Headless Output RGBA8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (Some(tex), Some(view))
    } else {
        (None, None)
    };

    RenderTargets {
        width,
        height,
        hdr_view,
        bloom_view,
        depth_view,
        postfx_bloom_bg,
        postfx_composite_bg,
        headless_color,
        headless_view,
    }
}

fn build_env_uniform(env: &holo3_world::EnvironmentSettings, sun_dir: Vec3) -> EnvironmentUniform {
    let (zenith, horizon, ground, sky_mode, turbidity, rayleigh, mie, sun_v) = match env.sky {
        SkyMode::SolidColor(c) => (c, c, c, 0.0, 2.0, 1.0, 1.0, sun_dir),
        SkyMode::Gradient {
            zenith,
            horizon,
            ground,
        } => (zenith, horizon, ground, 1.0, 2.0, 1.0, 1.0, sun_dir),
        SkyMode::PhysicalAtmosphere {
            sun_elevation_deg,
            sun_azimuth_deg,
            turbidity,
            rayleigh_scale,
            mie_scale,
        } => {
            let elev = sun_elevation_deg.to_radians();
            let azim = sun_azimuth_deg.to_radians();
            let s = Vec3::new(elev.cos() * azim.sin(), elev.sin(), elev.cos() * azim.cos())
                .normalize_or(Vec3::Y);
            (
                [0.06, 0.22, 0.62],
                [0.52, 0.72, 0.92],
                [0.14, 0.13, 0.12],
                2.0,
                turbidity,
                rayleigh_scale,
                mie_scale,
                s,
            )
        }
        SkyMode::EnvironmentMap { intensity, .. } => (
            [
                env.ambient_color[0] * intensity,
                env.ambient_color[1] * intensity,
                env.ambient_color[2] * intensity,
            ],
            env.ambient_color,
            [0.1, 0.1, 0.1],
            1.0,
            2.0,
            1.0,
            1.0,
            sun_dir,
        ),
    };

    let (fog_mode, fog_col, fog_d_or_start, fog_end_or_falloff, fog_base_h) = match env.fog {
        FogSettings::None => (0.0, [0.5, 0.6, 0.7], 0.0, 100.0, 0.0),
        FogSettings::Linear { color, start, end } => (1.0, color, start, end, 0.0),
        FogSettings::ExponentialHeight {
            color,
            density,
            height_falloff,
            base_height,
        } => (2.0, color, density, height_falloff, base_height),
    };

    EnvironmentUniform {
        zenith_color: [zenith[0], zenith[1], zenith[2], sky_mode],
        horizon_color: [horizon[0], horizon[1], horizon[2], env.ambient_intensity],
        ground_color: [ground[0], ground[1], ground[2], fog_mode],
        sun_dir_turbidity: [sun_v.x, sun_v.y, sun_v.z, turbidity],
        fog_color_density: [fog_col[0], fog_col[1], fog_col[2], fog_d_or_start],
        fog_params: [fog_end_or_falloff, fog_base_h, rayleigh, mie],
    }
}
