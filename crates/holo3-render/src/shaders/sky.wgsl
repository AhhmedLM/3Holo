// Procedural Physical Atmosphere / Gradient / Solid Skybox shader (WebGPU + WebGL2 compatible).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>, // xyz = position, w = exposure_scale
    params: vec4<f32>,              // x = time, y = debug_view, z = shadow_enabled, w = shadow_bias
};

struct EnvironmentUniform {
    zenith_color: vec4<f32>,   // rgb + sky_mode (0=solid, 1=gradient, 2=physical)
    horizon_color: vec4<f32>,  // rgb + ambient_intensity
    ground_color: vec4<f32>,   // rgb + fog_mode (0=none, 1=linear, 2=exp_height)
    sun_dir_turbidity: vec4<f32>, // xyz = unit dir to sun, w = turbidity
    fog_color_density: vec4<f32>, // rgb + density/start
    fog_params: vec4<f32>,     // x = end/falloff, y = base_height, z = rayleigh, w = mie
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;
@group(0) @binding(1)
var<uniform> env: EnvironmentUniform;

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    // Fullscreen triangle covering [-1, 1] NDC.
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(p, 0.99999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    // Reconstruct world ray direction through inv_view_proj.
    let near_p = cam.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_p = cam.inv_view_proj * vec4<f32>(in.ndc, 0.5, 1.0);
    let dir = normalize((far_p.xyz / far_p.w) - (near_p.xyz / near_p.w));

    let mode = i32(env.zenith_color.w + 0.5);
    var color = env.zenith_color.rgb;

    if (mode == 1) {
        // 3-stop studio sky dome gradient
        let up = dir.y;
        if (up >= 0.0) {
            color = mix(env.horizon_color.rgb, env.zenith_color.rgb, pow(clamp(up, 0.0, 1.0), 0.55));
        } else {
            color = mix(env.horizon_color.rgb, env.ground_color.rgb, pow(clamp(-up, 0.0, 1.0), 0.45));
        }
    } else if (mode == 2) {
        // Physically inspired Rayleigh + Mie sky scattering
        let sun_dir = normalize(env.sun_dir_turbidity.xyz);
        let cos_theta = clamp(dot(dir, sun_dir), -1.0, 1.0);
        let elevation = clamp(dir.y, 0.0, 1.0);
        let horizon_glow = pow(1.0 - elevation, 3.5);

        let rayleigh_base = mix(env.horizon_color.rgb, env.zenith_color.rgb, pow(elevation, 0.45));
        let mie_phase = pow(max(cos_theta, 0.0), 12.0) * 0.45 * env.fog_params.w;
        let sun_disc = smoothstep(0.9993, 0.99985, cos_theta) * 8.0;
        let warm_sun = vec3<f32>(1.0, 0.92, 0.78);

        if (dir.y >= 0.0) {
            color = rayleigh_base * env.fog_params.z
                + warm_sun * (horizon_glow * 0.28 + mie_phase + sun_disc);
        } else {
            color = mix(env.horizon_color.rgb * 0.65, env.ground_color.rgb, clamp(-dir.y * 4.0, 0.0, 1.0));
        }
    }

    return vec4<f32>(color, 1.0);
}
