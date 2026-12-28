// 3Holo Physical PBR Metallic-Roughness + Clearcoat + Sheen + PCF Shadows + Analytical IBL
// + Fog + UE5-style Debug Buffer Views (WebGPU & WebGL2 downlevel compatible).

const PI: f32 = 3.14159265359;
const MAX_LIGHTS: u32 = 255u;
const LIGHT_TILE_X: u32 = 16u;
const LIGHT_TILE_Y: u32 = 16u;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>, // xyz = position, w = exposure_scale
    params: vec4<f32>,              // x = time, y = debug_view, z = shadow_enabled, w = shadow_bias
};

struct EnvironmentUniform {
    zenith_color: vec4<f32>,
    horizon_color: vec4<f32>,
    ground_color: vec4<f32>,
    sun_dir_turbidity: vec4<f32>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
};

struct LightGpu {
    position_type: vec4<f32>,      // xyz = world pos, w = kind (0=dir, 1=point, 2=spot, 3=area)
    direction_range: vec4<f32>,    // xyz = unit forward dir, w = max range
    color_intensity: vec4<f32>,    // rgb = linear color, w = intensity
    spot_params: vec4<f32>,        // x = cos(inner), y = cos(outer), z = radius, w = cast_shadows
};

struct LightsUniform {
    count: vec4<u32>,              // x = active light count, y = tile_x, z = tile_y, w = bitmask word count
    lights: array<LightGpu, 255>,
};

struct LightTileGridUniform {
    screen_info: vec4<f32>,        // xy = 1/width, 1/height; zw = tile_x, tile_y
    masks: array<vec4<u32>, 512>,  // 256 tiles * 2 vec4<u32> (256 light bits per tile)
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;
@group(0) @binding(1)
var<uniform> env: EnvironmentUniform;
@group(0) @binding(2)
var<uniform> light_data: LightsUniform;
@group(0) @binding(3)
var shadow_map: texture_depth_2d;
@group(0) @binding(4)
var shadow_sampler: sampler_comparison;
@group(0) @binding(5)
var<uniform> tile_grid: LightTileGridUniform;

@group(1) @binding(0)
var albedo_tex: texture_2d<f32>;
@group(1) @binding(1)
var albedo_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv0: vec2<f32>,
};

// Per-instance payload allows automatic GPU instancing across MaterialInstances with
// different colors, roughness, metallic, clearcoat, and emissive in ONE draw call!
struct InstanceIn {
    @location(4) model_0: vec4<f32>,
    @location(5) model_1: vec4<f32>,
    @location(6) model_2: vec4<f32>,
    @location(7) model_3: vec4<f32>,
    @location(8) base_color: vec4<f32>,
    @location(9) pbr_params: vec4<f32>,      // x=metallic, y=roughness, z=clearcoat, w=clearcoat_rough
    @location(10) emissive_flags: vec4<f32>, // rgb=emissive*strength, w=shading_flags (bit0=unlit, bit1=receive_shadow)
};

struct FragIn {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) base_color: vec4<f32>,
    @location(4) pbr_params: vec4<f32>,
    @location(5) emissive_flags: vec4<f32>,
    @location(6) shadow_pos: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> FragIn {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = (model * vec4<f32>(v.position, 1.0)).xyz;
    // Cofactor normal matrix preserves accurate shading under non-uniform and mirrored scales.
    let m0 = inst.model_0.xyz;
    let m1 = inst.model_1.xyz;
    let m2 = inst.model_2.xyz;
    let c0 = cross(m1, m2);
    let c1 = cross(m2, m0);
    let c2 = cross(m0, m1);
    let det = dot(m0, c0);
    let det_sign = select(1.0, -1.0, det < 0.0);
    let normal_mat = mat3x3<f32>(c0, c1, c2);
    let transformed_n = (normal_mat * v.normal) * det_sign;
    let n_len_sq = dot(transformed_n, transformed_n);
    let world_normal = select(vec3<f32>(0.0, 1.0, 0.0), transformed_n * inverseSqrt(n_len_sq), n_len_sq > 1e-12);

    var out: FragIn;
    out.clip_pos = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv0 = v.uv0;
    out.base_color = inst.base_color;
    out.pbr_params = inst.pbr_params;
    out.emissive_flags = inst.emissive_flags;
    // Normal-offset shadow position reduces acne without peter-panning.
    let shadow_world = world_pos + world_normal * 0.025;
    out.shadow_pos = cam.light_view_proj * vec4<f32>(shadow_world, 1.0);
    return out;
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let t = clamp(1.0 - cos_theta, 0.0, 1.0);
    let t2 = t * t;
    return f0 + (vec3<f32>(1.0) - f0) * (t2 * t2 * t);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let t = clamp(1.0 - cos_theta, 0.0, 1.0);
    let t2 = t * t;
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * (t2 * t2 * t);
}

// Analytical sky-dome reflection sampler matching sky.wgsl for crisp metallic IBL everywhere.
fn sample_analytical_ibl(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let up = dir.y;
    var sky: vec3<f32>;
    if (up >= 0.0) {
        sky = mix(env.horizon_color.rgb, env.zenith_color.rgb, pow(clamp(up, 0.0, 1.0), 0.55));
    } else {
        sky = mix(env.horizon_color.rgb * 0.6, env.ground_color.rgb, pow(clamp(-up, 0.0, 1.0), 0.5));
    }
    let sun_dir = normalize(env.sun_dir_turbidity.xyz);
    let sun_align = max(dot(dir, sun_dir), 0.0);
    let spec_exp = mix(96.0, 3.0, roughness * roughness);
    let sun_lobe = pow(sun_align, spec_exp) * mix(2.4, 0.15, roughness);
    return sky + vec3<f32>(1.0, 0.95, 0.85) * sun_lobe;
}

// 3x3 PCF shadow sampling (WebGPU + WebGL2 compatible).
fn compute_shadow_factor(shadow_pos: vec4<f32>, n_dot_l: f32) -> f32 {
    if (cam.params.z < 0.5) {
        return 1.0;
    }
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-6);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    let depth = proj.z;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }

    let bias = max(cam.params.w * (1.0 - n_dot_l), cam.params.w * 0.35);
    let texel = 1.0 / 2048.0;
    var visibility = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel * 1.35;
            visibility = visibility + textureSampleCompare(
                shadow_map,
                shadow_sampler,
                uv + offset,
                depth - bias
            );
        }
    }
    return visibility / 9.0;
}

@fragment
fn fs_main(in: FragIn) -> @location(0) vec4<f32> {
    let tex_color = textureSample(albedo_tex, albedo_sampler, in.uv0);
    let albedo = in.base_color.rgb * tex_color.rgb;
    let alpha = in.base_color.a * tex_color.a;
    let metallic = clamp(in.pbr_params.x, 0.0, 1.0);
    let roughness = clamp(in.pbr_params.y, 0.04, 1.0);
    let clearcoat = clamp(in.pbr_params.z, 0.0, 1.0);
    let clearcoat_rough = clamp(in.pbr_params.w, 0.04, 1.0);
    let emissive = in.emissive_flags.rgb;
    let flags = u32(in.emissive_flags.w + 0.5);
    let is_unlit = (flags & 1u) != 0u;
    let receive_shadows = (flags & 2u) != 0u;

    let n = normalize(in.world_normal);
    let v = normalize(cam.camera_pos_exposure.xyz - in.world_pos);
    let n_dot_v = max(dot(n, v), 1e-4);

    // UE5-style live Debug Buffer Views (Alt+1..7 equivalent in 3Holo Studio).
    let debug_mode = i32(cam.params.y + 0.5);
    if (debug_mode == 1) {
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    } else if (debug_mode == 2) {
        return vec4<f32>(vec3<f32>(roughness), 1.0);
    } else if (debug_mode == 3) {
        return vec4<f32>(vec3<f32>(metallic), 1.0);
    } else if (debug_mode == 4) {
        return vec4<f32>(albedo, 1.0);
    } else if (debug_mode == 5) {
        let dist = length(cam.camera_pos_exposure.xyz - in.world_pos);
        let d = 1.0 / (1.0 + dist * 0.12);
        return vec4<f32>(vec3<f32>(d), 1.0);
    } else if (debug_mode == 6) {
        let chk = (floor(in.uv0.x * 8.0) + floor(in.uv0.y * 8.0)) % 2.0;
        return vec4<f32>(in.uv0.x, in.uv0.y, chk * 0.65, 1.0);
    }

    if (is_unlit) {
        return vec4<f32>(albedo + emissive, alpha);
    }

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let inv_pi = 1.0 / PI;
    var lo = vec3<f32>(0.0);

    let active_lights = min(light_data.count.x, MAX_LIGHTS);
    let word_count = min(light_data.count.w, 8u);
    var shadow_applied = false;

    if (active_lights > 0u && word_count > 0u) {
        let tx = min(
            u32(max(in.clip_pos.x * tile_grid.screen_info.x, 0.0) * tile_grid.screen_info.z),
            LIGHT_TILE_X - 1u
        );
        let ty = min(
            u32(max(in.clip_pos.y * tile_grid.screen_info.y, 0.0) * tile_grid.screen_info.w),
            LIGHT_TILE_Y - 1u
        );
        let tile_base = (ty * LIGHT_TILE_X + tx) * 2u;
        let mask_lo = tile_grid.masks[tile_base];
        let mask_hi = tile_grid.masks[tile_base + 1u];

        for (var w = 0u; w < word_count; w = w + 1u) {
            var mask: u32 = 0u;
            switch (w) {
                case 0u: { mask = mask_lo.x; }
                case 1u: { mask = mask_lo.y; }
                case 2u: { mask = mask_lo.z; }
                case 3u: { mask = mask_lo.w; }
                case 4u: { mask = mask_hi.x; }
                case 5u: { mask = mask_hi.y; }
                case 6u: { mask = mask_hi.z; }
                default: { mask = mask_hi.w; }
            }
            let word_base = w << 5u;

            while (mask != 0u) {
                let bit = countTrailingZeros(mask);
                mask = mask & (mask - 1u);
                let i = word_base | bit;
                if (i >= active_lights) {
                    break;
                }

                let lgt = light_data.lights[i];
                let kind = i32(lgt.position_type.w + 0.5);

                var l_dir: vec3<f32>;
                var attenuation = 1.0;

                if (kind == 0) {
                    // Directional light (direction points away from light source)
                    l_dir = normalize(-lgt.direction_range.xyz);
                } else {
                    let to_light = lgt.position_type.xyz - in.world_pos;
                    let range = max(lgt.direction_range.w, 0.01);
                    let range_sq = range * range;
                    let dist_sq = dot(to_light, to_light);
                    if (dist_sq >= range_sq) {
                        continue;
                    }
                    let dist = max(sqrt(dist_sq), 1e-4);
                    l_dir = to_light / dist;
                    let ratio_sq = dist_sq / range_sq;
                    let w_term = clamp(1.0 - ratio_sq * ratio_sq, 0.0, 1.0);
                    attenuation = (w_term * w_term) / max(dist_sq + 0.05, 0.05);

                    if (kind == 2) {
                        // Spot cone smooth falloff
                        let spot_dir = normalize(lgt.direction_range.xyz);
                        let cos_angle = dot(-l_dir, spot_dir);
                        let inner_c = lgt.spot_params.x;
                        let outer_c = lgt.spot_params.y;
                        let spot_factor = clamp((cos_angle - outer_c) / max(inner_c - outer_c, 1e-4), 0.0, 1.0);
                        if (spot_factor <= 0.0) {
                            continue;
                        }
                        attenuation = attenuation * spot_factor * spot_factor;
                    }
                }

                let n_dot_l = max(dot(n, l_dir), 0.0);
                if (n_dot_l <= 0.0) {
                    continue;
                }

                var shadow_vis = 1.0;
                if (kind == 0 && !shadow_applied && receive_shadows && lgt.spot_params.w > 0.5) {
                    shadow_vis = compute_shadow_factor(in.shadow_pos, n_dot_l);
                    shadow_applied = true;
                }

                let h = normalize(v + l_dir);
                let n_dot_h = max(dot(n, h), 0.0);
                let h_dot_v = max(dot(h, v), 0.0);

                let ndf = distribution_ggx(n_dot_h, roughness);
                let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
                let fresnel = fresnel_schlick(h_dot_v, f0);

                let specular = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-5);
                let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
                let diffuse = kd * albedo * inv_pi;

                // Secondary Clearcoat lobe (UE5 ClearCoat shading model)
                var coat_spec = vec3<f32>(0.0);
                if (clearcoat > 0.001) {
                    let d_c = distribution_ggx(n_dot_h, clearcoat_rough);
                    let g_c = geometry_smith(n_dot_v, n_dot_l, clearcoat_rough);
                    let f_c = fresnel_schlick(h_dot_v, vec3<f32>(0.04));
                    coat_spec = clearcoat * (d_c * g_c * f_c) / max(4.0 * n_dot_v * n_dot_l, 1e-5);
                }

                let radiance = lgt.color_intensity.rgb * lgt.color_intensity.w * attenuation;
                lo = lo + (diffuse + specular + coat_spec) * radiance * n_dot_l * shadow_vis;
            }
        }
    }

    // Hemispherical diffuse irradiance + glossy analytical environment reflection (IBL)
    let r_dir = reflect(-v, n);
    let env_diffuse = mix(env.ground_color.rgb, env.zenith_color.rgb, n.y * 0.5 + 0.5) * 0.65
        + env.horizon_color.rgb * 0.35;
    let env_specular = sample_analytical_ibl(r_dir, roughness);
    let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
    let ibl_scale = max(env.horizon_color.w, 0.0);
    let ambient = (kd_ibl * albedo * env_diffuse + f_ibl * env_specular * mix(1.0, 0.35, roughness))
        * ibl_scale;

    var color = ambient + lo + emissive;

    // Optional Distance or UE5 Exponential Height Fog
    let fog_mode = i32(env.ground_color.w + 0.5);
    if (fog_mode > 0) {
        let dist = length(cam.camera_pos_exposure.xyz - in.world_pos);
        var fog_factor = 0.0;
        if (fog_mode == 1) {
            let start = env.fog_color_density.w;
            let end = max(env.fog_params.x, start + 0.01);
            fog_factor = clamp((dist - start) / (end - start), 0.0, 1.0);
        } else {
            let density = env.fog_color_density.w;
            let height_falloff = env.fog_params.x;
            let base_h = env.fog_params.y;
            let h_att = exp(-max(in.world_pos.y - base_h, 0.0) * height_falloff);
            fog_factor = 1.0 - exp(-dist * density * h_att);
        }
        color = mix(color, env.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }

    return vec4<f32>(color, alpha);
}
