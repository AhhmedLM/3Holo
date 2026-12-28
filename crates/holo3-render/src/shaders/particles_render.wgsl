// Instanced glowing particle billboard shader (works on WebGPU, Native, AND WebGL2 fallback!).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

struct ParticleInst {
    @location(0) pos_age: vec4<f32>,
    @location(1) vel_size: vec4<f32>,
    @location(2) color_life: vec4<f32>,
};

struct Out {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) alpha: f32,
};

@vertex
fn vs_particle(@builtin(vertex_index) vid: u32, p: ParticleInst) -> Out {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let corner = corners[vid];
    let to_cam = normalize(cam.camera_pos_exposure.xyz - p.pos_age.xyz);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), to_cam));
    let up = cross(to_cam, right);

    let age = clamp(p.pos_age.w, 0.0, 1.0);
    let fade = sin(age * 3.14159265);
    let size = p.vel_size.w * (0.4 + 0.6 * fade);

    let world = p.pos_age.xyz + (right * corner.x + up * corner.y) * size;
    var out: Out;
    out.clip_pos = cam.view_proj * vec4<f32>(world, 1.0);
    out.quad_uv = corner;
    out.color = p.color_life.rgb;
    out.alpha = fade;
    return out;
}

@fragment
fn fs_particle(in: Out) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let glow = exp(-r2 * 3.2) * in.alpha;
    return vec4<f32>(in.color * glow, glow);
}
