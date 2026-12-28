// 3Holo Post-Processing Pipeline: Bright-Pass Bloom + FXAA + AgX / ACES Filmic / Reinhard Tone Mapping.

struct PostFxUniform {
    texel_size: vec4<f32>,      // xy = 1/width, 1/height; z = bloom_threshold; w = bloom_intensity
    color_params: vec4<f32>,    // x = exposure_mult; y = saturation; z = contrast; w = tone_map_mode (0=AgX,1=ACES,2=Reinhard,3=Linear)
    flags: vec4<f32>,           // x = fxaa_enabled (0/1); y = bloom_enabled (0/1); z = bloom_scatter; w = debug_bypass
};

@group(0) @binding(0)
var<uniform> postfx: PostFxUniform;
@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;
@group(0) @binding(2)
var bloom_tex: texture_2d<f32>;
@group(0) @binding(3)
var linear_sampler: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(2.0, 0.0),
        vec2<f32>(0.0, 0.0)
    );
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Pass 1: Soft-knee HDR bright-pass extraction + 9-tap Kawase-style blur into half-res bloom target.
@fragment
fn fs_bloom_extract(in: FullscreenOut) -> @location(0) vec4<f32> {
    let px = postfx.texel_size.xy * (1.5 + postfx.flags.z * 2.5);
    let threshold = postfx.texel_size.z;

    let c0 = textureSample(hdr_tex, linear_sampler, in.uv).rgb;
    let c1 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(px.x, px.y)).rgb;
    let c2 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(-px.x, px.y)).rgb;
    let c3 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(px.x, -px.y)).rgb;
    let c4 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(-px.x, -px.y)).rgb;
    let c5 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(px.x * 2.0, 0.0)).rgb;
    let c6 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(-px.x * 2.0, 0.0)).rgb;
    let c7 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(0.0, px.y * 2.0)).rgb;
    let c8 = textureSample(hdr_tex, linear_sampler, in.uv + vec2<f32>(0.0, -px.y * 2.0)).rgb;

    let avg = (c0 * 4.0 + (c1 + c2 + c3 + c4) * 2.0 + (c5 + c6 + c7 + c8)) / 16.0;
    let lum = luma(avg);
    let soft = clamp((lum - threshold * 0.75) / max(threshold * 0.5, 0.05), 0.0, 1.0);
    let contrib = max(lum - threshold, 0.0) + soft * soft * 0.25;
    let bloom = avg * (contrib / max(lum, 1e-4));
    return vec4<f32>(max(bloom, vec3<f32>(0.0)), 1.0);
}

// ACES Filmic fitted curve (Narkowicz).
fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Troy Sobotka AgX-inspired smooth highlight-desaturating curve.
fn tonemap_agx(color_in: vec3<f32>) -> vec3<f32> {
    let m_in = mat3x3<f32>(
        vec3<f32>(0.842479, 0.042328, 0.042376),
        vec3<f32>(0.078434, 0.878469, 0.078434),
        vec3<f32>(0.079224, 0.079166, 0.879143)
    );
    let m_out = mat3x3<f32>(
        vec3<f32>(1.196879, -0.052897, -0.052972),
        vec3<f32>(-0.098021, 1.151903, -0.098043),
        vec3<f32>(-0.099030, -0.098961, 1.151074)
    );
    var v = max(m_in * color_in, vec3<f32>(1e-6));
    v = clamp((log2(v) - (-12.47393)) / (4.026069 - (-12.47393)), vec3<f32>(0.0), vec3<f32>(1.0));
    // Smooth sigmoid approximation (AgX outputs display-referred sRGB; decode back to linear for unified grading + sRGB encode)
    let x2 = v * v;
    let x4 = x2 * x2;
    v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
    let srgb_out = clamp(m_out * v, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(srgb_out, vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) * 1.055 - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn sample_fxaa(uv: vec2<f32>) -> vec3<f32> {
    let center = textureSample(hdr_tex, linear_sampler, uv).rgb;
    if (postfx.flags.x < 0.5) {
        return center;
    }
    let px = postfx.texel_size.xy;
    let nw = textureSample(hdr_tex, linear_sampler, uv + vec2<f32>(-px.x, -px.y)).rgb;
    let ne = textureSample(hdr_tex, linear_sampler, uv + vec2<f32>(px.x, -px.y)).rgb;
    let sw = textureSample(hdr_tex, linear_sampler, uv + vec2<f32>(-px.x, px.y)).rgb;
    let se = textureSample(hdr_tex, linear_sampler, uv + vec2<f32>(px.x, px.y)).rgb;

    let l_c = luma(center);
    let l_nw = luma(nw);
    let l_ne = luma(ne);
    let l_sw = luma(sw);
    let l_se = luma(se);

    let l_min = min(l_c, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_c, max(max(l_nw, l_ne), max(l_sw, l_se)));
    if (l_max - l_min < max(0.0312, l_max * 0.125)) {
        return center;
    }

    var dir = vec2<f32>(
        -((l_nw + l_ne) - (l_sw + l_se)),
        ((l_nw + l_sw) - (l_ne + l_se))
    );
    let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 1.0 / 128.0);
    let rcp_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
    dir = clamp(dir * rcp_min, vec2<f32>(-4.0), vec2<f32>(4.0)) * px;

    let a = 0.5 * (
        textureSample(hdr_tex, linear_sampler, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
        textureSample(hdr_tex, linear_sampler, uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    let b = a * 0.5 + 0.25 * (
        textureSample(hdr_tex, linear_sampler, uv + dir * -0.5).rgb +
        textureSample(hdr_tex, linear_sampler, uv + dir * 0.5).rgb
    );
    let l_b = luma(b);
    if (l_b < l_min || l_b > l_max) {
        return a;
    }
    return b;
}

// Jorge Jimenez Interleaved Gradient Noise converted to a zero-mean Triangular PDF in [-1, 1]
// to eliminate visible 8-bit color banding on smooth dark gradients and low-light floors.
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn triangular_dither(pixel: vec2<f32>) -> vec3<f32> {
    let r = ign(pixel);
    let g = ign(pixel + vec2<f32>(17.0, 59.0));
    let b = ign(pixel + vec2<f32>(43.0, 29.0));
    let n = vec3<f32>(r, g, b) * 2.0 - vec3<f32>(1.0);
    // Remap uniform [-1, 1] to triangular PDF in [-1, 1] for perceptually smooth blue-like dither.
    let tri = sign(n) * (vec3<f32>(1.0) - sqrt(max(vec3<f32>(1.0) - abs(n), vec3<f32>(0.0))));
    return tri * (0.75 / 255.0);
}

// Pass 2: FXAA + Bloom composite + Exposure + Tone Mapping + Color Grading + sRGB + Dither.
@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    var hdr = sample_fxaa(in.uv);

    // Bypass tone-mapping & bloom when viewing UE5 Debug Buffers.
    if (postfx.flags.w > 0.5) {
        return vec4<f32>(linear_to_srgb(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0);
    }

    if (postfx.flags.y > 0.5) {
        let bloom = textureSample(bloom_tex, linear_sampler, in.uv).rgb;
        hdr = hdr + bloom * postfx.texel_size.w;
    }

    hdr = hdr * postfx.color_params.x;

    let mode = i32(postfx.color_params.w + 0.5);
    var mapped: vec3<f32>;
    if (mode == 0) {
        mapped = tonemap_agx(hdr);
    } else if (mode == 1) {
        mapped = tonemap_aces(hdr);
    } else if (mode == 2) {
        mapped = hdr / (vec3<f32>(1.0) + hdr);
    } else {
        mapped = clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Saturation & contrast grading
    let gray = vec3<f32>(luma(mapped));
    mapped = mix(gray, mapped, postfx.color_params.y);
    mapped = clamp((mapped - vec3<f32>(0.5)) * postfx.color_params.z + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));

    let srgb = clamp(linear_to_srgb(mapped) + triangular_dither(in.clip_pos.xy), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb, 1.0);
}
