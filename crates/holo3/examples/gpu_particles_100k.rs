//! 3Holo 100,000 GPU Compute Particles Demo — simulates 100k swirling HDR particles
//! directly in a WGSL Compute Shader (Tier 1 WebGPU / Tier 2 Native) with Bloom + ACES Filmic.

use holo3::prelude::*;

fn main() -> Result<()> {
    let out_dir = std::env::args().nth(1).unwrap_or_else(|| "out".to_owned());
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| HoloError::Serialization(format!("failed to create {out_dir}: {e}")))?;

    let mut engine = Engine::headless(1280, 720)?;
    engine.world.environment.sky = SkyMode::Gradient {
        zenith: [0.01, 0.015, 0.04],
        horizon: [0.03, 0.05, 0.11],
        ground: [0.008, 0.01, 0.02],
    };
    engine.world.environment.ambient_intensity = 0.25;
    engine.world.post_process.tone_mapping = ToneMapping::AcesFilmic;
    engine.world.post_process.bloom.enabled = true;
    engine.world.post_process.bloom.threshold = 0.8;
    engine.world.post_process.bloom.intensity = 0.35;

    let floor_mat = engine.add_pbr_material("ObsidianFloor", [0.08, 0.09, 0.12, 1.0], 0.9, 0.18)?;
    engine.add_plane("Floor", 30.0, 30.0, floor_mat, Transform::IDENTITY)?;

    let core_mat = {
        let mut m = Material::pbr("EmitterRing", [0.15, 0.85, 1.0, 1.0], 0.9, 0.2);
        m.surface.emissive = [0.2, 1.6, 3.0];
        m.surface.emissive_strength = 1.5;
        engine.world.add_material(m)?
    };
    engine.add_torus(
        "EmitterRing",
        1.5,
        0.12,
        core_mat,
        Transform::from_xyz(0.0, 0.15, 0.0),
    )?;

    engine.add_sun(
        "MoonLight",
        Lux(1_800.0),
        Vec3::new(-6.0, 12.0, 6.0),
        Vec3::ZERO,
    )?;
    engine.set_perspective_camera(Vec3::new(0.0, 3.6, 8.8), Vec3::new(0.0, 2.2, 0.0), 50.0)?;

    engine.enable_particles(ParticleEmitterConfig {
        origin: Vec3::new(0.0, 0.25, 0.0),
        gravity: Vec3::new(0.0, -2.2, 0.0),
        count: 100_000,
    });

    // Step GPU compute simulation several frames so the vortex swirls organically.
    let mut final_png = Vec::new();
    for step in 0..8 {
        if step < 7 {
            let _ = engine.renderer.render_to_rgba8(&mut engine.world, 0.033)?;
        } else {
            final_png = engine.render_png(0.033)?;
        }
    }

    let path = format!("{out_dir}/particles_100k.png");
    std::fs::write(&path, final_png)
        .map_err(|e| HoloError::Serialization(format!("failed writing {path}: {e}")))?;

    let stats = engine.stats();
    println!(
        "[3Holo 100k Particles] Saved {path} | Tier={} | Particles={} | DrawCalls={} | Passes={}",
        stats.tier.label(),
        stats.particle_count,
        stats.draw_calls,
        stats.passes.len(),
    );
    Ok(())
}
