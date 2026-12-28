//! High-scale GPU Compute Particle System (100,000+ particles on Tier 1/2)
//! with automatic seamless CPU fallback on Tier 0 WebGL2.

use holo3_core::Vec3;
use wgpu::util::DeviceExt;

use crate::gpu_types::{ParticleGpu, ParticleSimParams};
use crate::render_graph::CapabilityTier;

/// Configuration for a luminous 3D particle emitter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleEmitterConfig {
    /// World-space origin of the emitter.
    pub origin: Vec3,
    /// Gravity acceleration vector in `m/s^2`.
    pub gravity: Vec3,
    /// Number of simulated particles (e.g., `100_000` on WebGPU/Native).
    pub count: u32,
}

impl Default for ParticleEmitterConfig {
    fn default() -> Self {
        Self {
            origin: Vec3::new(0.0, 0.2, 0.0),
            gravity: Vec3::new(0.0, -3.8, 0.0),
            count: 20_000,
        }
    }
}

/// Manages GPU compute simulation + instanced additive billboard rendering for particles.
pub struct GpuParticleSystem {
    count: u32,
    config: ParticleEmitterConfig,
    use_compute: bool,
    elapsed: f32,
    particle_buffer: wgpu::Buffer,
    cpu_particles: Vec<ParticleGpu>,
    sim_uniform: wgpu::Buffer,
    compute_pipeline: Option<wgpu::ComputePipeline>,
    compute_bind_group: Option<wgpu::BindGroup>,
    render_pipeline: wgpu::RenderPipeline,
}

impl GpuParticleSystem {
    /// Initializes a particle system targeting `config.count` particles on `device`.
    pub fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        hdr_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        tier: CapabilityTier,
        config: ParticleEmitterConfig,
    ) -> Self {
        let count = config.count.clamp(1, 250_000);
        let use_compute = tier.supports_compute();

        let initial = build_initial_particles(count, config.origin);
        let buffer_usage = if use_compute {
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
        } else {
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
        };

        let particle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo Particle Buffer"),
            contents: bytemuck::cast_slice(&initial),
            usage: buffer_usage,
        });

        let sim_params = ParticleSimParams {
            emitter_dt: [config.origin.x, config.origin.y, config.origin.z, 0.016],
            gravity_time: [config.gravity.x, config.gravity.y, config.gravity.z, 0.0],
            counts: [count, 0, 0, 0],
        };
        let sim_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3Holo Particle Sim Uniform"),
            contents: bytemuck::bytes_of(&sim_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (compute_pipeline, compute_bind_group) = if use_compute {
            let cs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("3Holo Particle Compute WGSL"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/particles_compute.wgsl").into(),
                ),
            });
            let cs_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("3Holo Particle Compute BGL"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let cs_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("3Holo Particle Compute BG"),
                layout: &cs_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: sim_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: particle_buffer.as_entire_binding(),
                    },
                ],
            });
            let cs_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("3Holo Particle Compute Layout"),
                bind_group_layouts: &[&cs_bgl],
                push_constant_ranges: &[],
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("3Holo Particle Compute Pipeline"),
                layout: Some(&cs_layout),
                module: &cs_module,
                entry_point: Some("cs_update"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (Some(pipeline), Some(cs_bg))
        } else {
            (None, None)
        };

        let render_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3Holo Particle Render WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particles_render.wgsl").into()),
        });
        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3Holo Particle Render Layout"),
            bind_group_layouts: &[camera_bgl],
            push_constant_ranges: &[],
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3Holo Particle Render Pipeline"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &render_module,
                entry_point: Some("vs_particle"),
                buffers: &[ParticleGpu::layout()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_module,
                entry_point: Some("fs_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            count,
            config,
            use_compute,
            elapsed: 0.0,
            particle_buffer,
            cpu_particles: if use_compute { Vec::new() } else { initial },
            sim_uniform,
            compute_pipeline,
            compute_bind_group,
            render_pipeline,
        }
    }

    /// Number of active particles.
    #[inline]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Returns `true` if particles are simulated on the GPU via Compute Shaders.
    #[inline]
    pub const fn is_gpu_compute(&self) -> bool {
        self.use_compute
    }

    /// Updates emitter origin or gravity live.
    pub fn set_config(&mut self, origin: Vec3, gravity: Vec3) {
        self.config.origin = origin;
        self.config.gravity = gravity;
    }

    /// Advances particle simulation by `dt` seconds (dispatches GPU compute on Tier 1/2, or CPU step on Tier 0).
    pub fn step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
    ) -> u32 {
        let clamped_dt = dt.clamp(0.0, 0.05);
        self.elapsed += clamped_dt;

        if self.use_compute {
            let params = ParticleSimParams {
                emitter_dt: [
                    self.config.origin.x,
                    self.config.origin.y,
                    self.config.origin.z,
                    clamped_dt,
                ],
                gravity_time: [
                    self.config.gravity.x,
                    self.config.gravity.y,
                    self.config.gravity.z,
                    self.elapsed,
                ],
                counts: [self.count, 0, 0, 0],
            };
            queue.write_buffer(&self.sim_uniform, 0, bytemuck::bytes_of(&params));

            if let (Some(pipeline), Some(bg)) = (&self.compute_pipeline, &self.compute_bind_group) {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("3Holo Particle Compute Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, bg, &[]);
                let workgroups = self.count.div_ceil(64);
                cpass.dispatch_workgroups(workgroups, 1, 1);
                return 1;
            }
            0
        } else {
            // Tier 0 WebGL2 fallback: update on CPU and stream once to vertex buffer.
            for p in &mut self.cpu_particles {
                let life = p.color_life[3].max(0.25);
                let mut age = p.pos_age[3] + clamped_dt / life;
                if age >= 1.0 {
                    age -= 1.0;
                    p.pos_age[0] = self.config.origin.x;
                    p.pos_age[1] = self.config.origin.y;
                    p.pos_age[2] = self.config.origin.z;
                    p.vel_size[1] = 3.5;
                } else {
                    let rx = p.pos_age[0] - self.config.origin.x;
                    let rz = p.pos_age[2] - self.config.origin.z;
                    p.vel_size[0] += (self.config.gravity.x - rz * 1.15) * clamped_dt;
                    p.vel_size[1] += self.config.gravity.y * clamped_dt;
                    p.vel_size[2] += (self.config.gravity.z + rx * 1.15) * clamped_dt;
                    p.pos_age[0] += p.vel_size[0] * clamped_dt;
                    p.pos_age[1] += p.vel_size[1] * clamped_dt;
                    p.pos_age[2] += p.vel_size[2] * clamped_dt;
                }
                p.pos_age[3] = age;
            }
            queue.write_buffer(
                &self.particle_buffer,
                0,
                bytemuck::cast_slice(&self.cpu_particles),
            );
            0
        }
    }

    /// Draws all active particles in a single instanced billboard draw call.
    pub fn render<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        camera_bind_group: &'a wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.render_pipeline);
        pass.set_bind_group(0, camera_bind_group, &[]);
        pass.set_vertex_buffer(0, self.particle_buffer.slice(..));
        pass.draw(0..6, 0..self.count);
    }
}

fn hash_f32(mut n: u32) -> f32 {
    n = (n << 13) ^ n;
    n = n
        .wrapping_mul(n.wrapping_mul(n).wrapping_mul(15731).wrapping_add(789221))
        .wrapping_add(1376312589);
    ((n & 0x7fff_ffff) as f32) / 2_147_483_647.0
}

fn build_initial_particles(count: u32, origin: Vec3) -> Vec<ParticleGpu> {
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let s = i.wrapping_mul(747_796_405).wrapping_add(19);
        let arm = (i % 3) as f32 * (core::f32::consts::TAU / 3.0);
        let age = hash_f32(s.wrapping_add(31));
        let radius = 0.7 + hash_f32(s.wrapping_add(17)).powf(0.7) * 4.4 + age * 1.4;
        let spiral_angle = arm + radius * 0.9 + (hash_f32(s) - 0.5) * 0.55;
        let height = 0.2 + age * 5.2 + (hash_f32(s.wrapping_add(71)) - 0.5) * 0.6;
        let hue = hash_f32(s.wrapping_add(131));
        let color = if hue > 0.66 {
            [0.48, 0.18, 0.03]
        } else if hue > 0.33 {
            [0.36, 0.05, 0.44]
        } else {
            [0.03, 0.24, 0.52]
        };

        out.push(ParticleGpu {
            pos_age: [
                origin.x + spiral_angle.cos() * radius,
                origin.y + height,
                origin.z + spiral_angle.sin() * radius,
                age,
            ],
            vel_size: [
                -spiral_angle.sin() * (1.1 + radius * 0.3),
                1.2 + hash_f32(s.wrapping_add(53)) * 2.0,
                spiral_angle.cos() * (1.1 + radius * 0.3),
                0.015 + hash_f32(s.wrapping_add(97)) * 0.025,
            ],
            color_life: [
                color[0],
                color[1],
                color[2],
                2.0 + hash_f32(s.wrapping_add(157)) * 2.4,
            ],
        });
    }
    out
}
