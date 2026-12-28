//! Zero-copy batched command buffer protocol minimizing JS <-> WASM boundary crossings.
//!
//! Instead of issuing hundreds of individual `wasm-bindgen` calls per frame for node transforms,
//! visibility toggles, materials, camera updates, and PostFX tweaks, `@3holo/web` packs all
//! mutations into two flat typed arrays (`opcodes: Uint32Array`, `floats: Float32Array`) and
//! flushes them in a single call to [`execute_command_batch`].

use holo3::Engine;
use holo3::core::{Ev100, Handle, Kelvin, Lux, Quat, Transform, Vec3};
use holo3::render::DebugView;
use holo3::world::{
    AntiAliasing, ExposureMode, Light, LightKind, MaterialHandle, NodeHandle, ToneMapping,
};

/// Set node local transform:
/// - `u32`: `[CMD_SET_TRANSFORM, handle_lo, handle_hi]`
/// - `f32`: `[px, py, pz, qx, qy, qz, qw, sx, sy, sz]` (10 floats)
pub const CMD_SET_TRANSFORM: u32 = 1;

/// Set node visibility:
/// - `u32`: `[CMD_SET_VISIBLE, handle_lo, handle_hi, visible_bool]`
/// - `f32`: none
pub const CMD_SET_VISIBLE: u32 = 2;

/// Update master PBR material properties live (e.g., from 3Holo Studio):
/// - `u32`: `[CMD_SET_MATERIAL, mat_lo, mat_hi]`
/// - `f32`: `[r, g, b, a, metallic, roughness, clearcoat, emissive_strength]` (8 floats)
pub const CMD_SET_MATERIAL: u32 = 3;

/// Update active camera eye, target, and vertical FOV in degrees:
/// - `u32`: `[CMD_SET_CAMERA_LOOK_AT]`
/// - `f32`: `[ex, ey, ez, tx, ty, tz, fov_deg]` (7 floats)
pub const CMD_SET_CAMERA_LOOK_AT: u32 = 4;

/// Update Post-Processing volume settings live:
/// - `u32`: `[CMD_SET_POSTFX, tone_map_id, bloom_enabled, fxaa_enabled]`
/// - `f32`: `[exposure_comp, bloom_intensity, bloom_threshold, saturation, contrast]` (5 floats)
pub const CMD_SET_POSTFX: u32 = 5;

/// Switch UE5-style live viewport debug view:
/// - `u32`: `[CMD_SET_DEBUG_VIEW, debug_view_id]`
/// - `f32`: none
pub const CMD_SET_DEBUG_VIEW: u32 = 6;

/// Update primary directional sun position, illuminance (Lux), and color temperature (Kelvin):
/// - `u32`: `[CMD_SET_SUN, node_lo, node_hi]`
/// - `f32`: `[px, py, pz, lux, kelvin]` (5 floats)
pub const CMD_SET_SUN: u32 = 7;

/// Update camera exposure (EV100):
/// - `u32`: `[CMD_SET_EXPOSURE]`
/// - `f32`: `[ev100]` (1 float)
pub const CMD_SET_EXPOSURE: u32 = 8;

/// Bulk-update `count` node local transforms with a single opcode header:
/// - `u32`: `[CMD_SET_TRANSFORMS_BULK, count, lo_0, hi_0, ..., lo_{count-1}, hi_{count-1}]`
/// - `f32`: `10 * count` floats `[px, py, pz, qx, qy, qz, qw, sx, sy, sz]` per node
pub const CMD_SET_TRANSFORMS_BULK: u32 = 9;

/// Executes a packed binary command batch against `engine`, returning the count of processed commands.
pub fn execute_command_batch(engine: &mut Engine, opcodes: &[u32], floats: &[f32]) -> u32 {
    let mut ui = 0_usize;
    let mut fi = 0_usize;
    let mut executed = 0_u32;

    while let Some(&op) = opcodes.get(ui) {
        ui += 1;
        match op {
            CMD_SET_TRANSFORM => {
                let (Some(&lo), Some(&hi)) = (opcodes.get(ui), opcodes.get(ui + 1)) else {
                    break;
                };
                ui += 2;
                let Some(f) = floats.get(fi..fi + 10) else {
                    break;
                };
                fi += 10;
                let handle: NodeHandle = Handle::from_u64(u64::from(lo) | (u64::from(hi) << 32));
                let transform = Transform::from_trs(
                    Vec3::new(f[0], f[1], f[2]),
                    Quat::from_xyzw(f[3], f[4], f[5], f[6]),
                    Vec3::new(f[7], f[8], f[9]),
                );
                let _ = engine.world.set_transform(handle, transform);
                executed += 1;
            }
            CMD_SET_VISIBLE => {
                let (Some(&lo), Some(&hi), Some(&vis)) =
                    (opcodes.get(ui), opcodes.get(ui + 1), opcodes.get(ui + 2))
                else {
                    break;
                };
                ui += 3;
                let handle: NodeHandle = Handle::from_u64(u64::from(lo) | (u64::from(hi) << 32));
                let _ = engine.world.set_visible(handle, vis != 0);
                executed += 1;
            }
            CMD_SET_MATERIAL => {
                let (Some(&lo), Some(&hi)) = (opcodes.get(ui), opcodes.get(ui + 1)) else {
                    break;
                };
                ui += 2;
                let Some(f) = floats.get(fi..fi + 8) else {
                    break;
                };
                fi += 8;
                let mat_h: MaterialHandle = Handle::from_u64(u64::from(lo) | (u64::from(hi) << 32));
                if let Some(mat) = engine.world.materials.get_mut(mat_h) {
                    mat.surface.base_color = [f[0], f[1], f[2], f[3]];
                    mat.surface.metallic = f[4].clamp(0.0, 1.0);
                    mat.surface.roughness = f[5].clamp(0.04, 1.0);
                    mat.surface.clearcoat = f[6].clamp(0.0, 1.0);
                    mat.surface.emissive_strength = f[7].max(0.0);
                    mat.mark_dirty();
                }
                executed += 1;
            }
            CMD_SET_CAMERA_LOOK_AT => {
                let Some(f) = floats.get(fi..fi + 7) else {
                    break;
                };
                fi += 7;
                if let Some(cam_node) = engine.world.active_camera {
                    let eye = Vec3::new(f[0], f[1], f[2]);
                    let target = Vec3::new(f[3], f[4], f[5]);
                    let _ = engine.world.set_transform(
                        cam_node,
                        Transform::from_position(eye).looking_at(target, Vec3::Y),
                    );
                    if let Ok(Some(cam)) = engine.world.camera_mut(cam_node)
                        && let holo3::world::Projection::Perspective { fov_y_radians, .. } =
                            &mut cam.projection
                    {
                        *fov_y_radians = f[6].clamp(15.0, 130.0).to_radians();
                    }
                }
                executed += 1;
            }
            CMD_SET_POSTFX => {
                let (Some(&tone_id), Some(&bloom_on), Some(&fxaa_on)) =
                    (opcodes.get(ui), opcodes.get(ui + 1), opcodes.get(ui + 2))
                else {
                    break;
                };
                ui += 3;
                let Some(f) = floats.get(fi..fi + 5) else {
                    break;
                };
                fi += 5;
                let pp = &mut engine.world.post_process;
                pp.tone_mapping = match tone_id {
                    1 => ToneMapping::AcesFilmic,
                    2 => ToneMapping::Reinhard,
                    3 => ToneMapping::Linear,
                    _ => ToneMapping::AgX,
                };
                pp.bloom.enabled = bloom_on != 0;
                pp.anti_aliasing = if fxaa_on != 0 {
                    AntiAliasing::Fxaa
                } else {
                    AntiAliasing::None
                };
                pp.exposure_compensation = f[0];
                pp.bloom.intensity = f[1].max(0.0);
                pp.bloom.threshold = f[2].max(0.0);
                pp.saturation = f[3].clamp(0.0, 2.5);
                pp.contrast = f[4].clamp(0.2, 2.5);
                executed += 1;
            }
            CMD_SET_DEBUG_VIEW => {
                let Some(&mode) = opcodes.get(ui) else {
                    break;
                };
                ui += 1;
                engine.set_debug_view(DebugView::from_u32(mode));
                executed += 1;
            }
            CMD_SET_SUN => {
                let (Some(&lo), Some(&hi)) = (opcodes.get(ui), opcodes.get(ui + 1)) else {
                    break;
                };
                ui += 2;
                let Some(f) = floats.get(fi..fi + 5) else {
                    break;
                };
                fi += 5;
                let handle: NodeHandle = Handle::from_u64(u64::from(lo) | (u64::from(hi) << 32));
                let pos = Vec3::new(f[0], f[1], f[2]);
                let _ = engine.world.set_transform(
                    handle,
                    Transform::from_position(pos).looking_at(Vec3::ZERO, Vec3::Y),
                );
                if let Ok(Some(light)) = engine.world.light_mut(handle) {
                    if let LightKind::Directional { illuminance, .. } = &mut light.kind {
                        *illuminance = Lux(f[3].max(0.0));
                    }
                    light.temperature = Some(Kelvin(f[4].clamp(1_000.0, 20_000.0)));
                } else {
                    let _ = engine.world.set_light(
                        handle,
                        Some(
                            Light::directional(Lux(f[3]), Vec3::ONE)
                                .with_temperature(Kelvin(f[4]))
                                .with_shadows(true),
                        ),
                    );
                }
                executed += 1;
            }
            CMD_SET_EXPOSURE => {
                let Some(&ev) = floats.get(fi) else {
                    break;
                };
                fi += 1;
                if let Some(cam_node) = engine.world.active_camera
                    && let Ok(Some(cam)) = engine.world.camera_mut(cam_node)
                {
                    cam.exposure = ExposureMode::Manual(Ev100(ev));
                }
                executed += 1;
            }
            CMD_SET_TRANSFORMS_BULK => {
                let Some(&count_u32) = opcodes.get(ui) else {
                    break;
                };
                ui += 1;
                let count = count_u32 as usize;
                let u_needed = count.saturating_mul(2);
                let f_needed = count.saturating_mul(10);
                let (Some(h_words), Some(f_vals)) = (
                    opcodes.get(ui..ui.saturating_add(u_needed)),
                    floats.get(fi..fi.saturating_add(f_needed)),
                ) else {
                    break;
                };
                ui += u_needed;
                fi += f_needed;
                for i in 0..count {
                    let lo = h_words[i * 2];
                    let hi = h_words[i * 2 + 1];
                    let f = &f_vals[i * 10..i * 10 + 10];
                    let handle: NodeHandle =
                        Handle::from_u64(u64::from(lo) | (u64::from(hi) << 32));
                    let transform = Transform::from_trs(
                        Vec3::new(f[0], f[1], f[2]),
                        Quat::from_xyzw(f[3], f[4], f[5], f[6]),
                        Vec3::new(f[7], f[8], f[9]),
                    );
                    let _ = engine.world.set_transform(handle, transform);
                }
                executed += count_u32;
            }
            _ => break,
        }
    }

    executed
}
