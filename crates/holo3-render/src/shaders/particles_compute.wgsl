// Tier 1/2 GPU Compute Particle Simulation (100,000+ particles) + Additive Glowing Billboards.

struct Particle {
    pos_age: vec4<f32>,    // xyz = position, w = normalized age [0, 1]
    vel_size: vec4<f32>,   // xyz = velocity, w = billboard size
    color_life: vec4<f32>, // rgb = HDR color, w = lifetime seconds
};

struct SimParams {
    emitter_dt: vec4<f32>,   // xyz = emitter origin, w = delta_seconds
    gravity_time: vec4<f32>, // xyz = gravity, w = elapsed_time
    counts: vec4<u32>,       // x = particle_count
};

@group(0) @binding(0)
var<uniform> sim: SimParams;
@group(0) @binding(1)
var<storage, read_write> particles: array<Particle>;

fn hash_u32(n_in: u32) -> f32 {
    var n = (n_in << 13u) ^ n_in;
    n = n * (n * n * 15731u + 789221u) + 1376312589u;
    return f32(n & 0x7fffffffu) / 2147483647.0;
}

@compute @workgroup_size(64)
fn cs_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sim.counts.x) {
        return;
    }

    var p = particles[idx];
    let dt = clamp(sim.emitter_dt.w, 0.0, 0.05);
    let life = max(p.color_life.w, 0.25);
    var age = p.pos_age.w + dt / life;

    if (age >= 1.0) {
        // Respawn in energetic luminous vortex / fountain cone.
        let seed = idx * 747796405u + u32(sim.gravity_time.w * 1000.0);
        let a = hash_u32(seed) * 6.2831853;
        let r = sqrt(hash_u32(seed + 17u)) * 1.4;
        let speed = 2.5 + hash_u32(seed + 31u) * 4.5;
        let spread = 0.45 + hash_u32(seed + 53u) * 1.1;

        p.pos_age = vec4<f32>(
            sim.emitter_dt.x + cos(a) * r,
            sim.emitter_dt.y + hash_u32(seed + 71u) * 0.25,
            sim.emitter_dt.z + sin(a) * r,
            fract(age)
        );
        p.vel_size = vec4<f32>(
            cos(a) * spread,
            speed,
            sin(a) * spread,
            0.035 + hash_u32(seed + 97u) * 0.055
        );
        // Vibrant cyan -> gold -> magenta HDR sparks (triggers Bloom!)
        let hue_sel = hash_u32(seed + 131u);
        var col = vec3<f32>(0.25, 1.8, 3.2);
        if (hue_sel > 0.66) {
            col = vec3<f32>(3.0, 1.35, 0.25);
        } else if (hue_sel > 0.33) {
            col = vec3<f32>(2.4, 0.35, 2.8);
        }
        p.color_life = vec4<f32>(col, 1.6 + hash_u32(seed + 157u) * 2.2);
    } else {
        // Swirling curl + gravity integration
        let rel = p.pos_age.xyz - sim.emitter_dt.xyz;
        let swirl = vec3<f32>(-rel.z, 0.0, rel.x) * 1.15;
        let vel = p.vel_size.xyz + (sim.gravity_time.xyz + swirl) * dt;
        let pos = p.pos_age.xyz + vel * dt;
        p.pos_age = vec4<f32>(pos, age);
        p.vel_size = vec4<f32>(vel, p.vel_size.w);
    }

    particles[idx] = p;
}
