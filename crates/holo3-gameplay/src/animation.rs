//! Skeletal skinning, keyframe channel evaluation (Step / Linear / CubicSpline),
//! morph targets, and smooth cross-fade animation blending.

use std::collections::HashMap;

use holo3_assets::{
    GltfAnimationChannel, GltfAnimationClip, GltfChannelOutputs, GltfInterpolation,
    MorphTargetData, SkinInfluence,
};
use holo3_core::{Aabb, BoundingSphere, Mat4, Quat, Transform, Vec3};
use holo3_world::{MeshData, NodeHandle, World};

/// Runtime skeletal rig bound to live scene [`NodeHandle`]s.
#[derive(Debug, Clone)]
pub struct Skeleton {
    /// Human-readable rig name.
    pub name: String,
    /// Joint scene node handles matching glTF joint order.
    pub joints: Vec<NodeHandle>,
    /// Inverse bind-pose matrices (`joint_world * ibm = skin_matrix`).
    pub inverse_bind_matrices: Vec<Mat4>,
}

impl Skeleton {
    /// Computes the current joint skinning matrix palette (`world_joint[i] * ibm[i]`).
    ///
    /// Expects `world.propagate_transforms()` to have been called for the current frame.
    pub fn compute_joint_palette(&self, world: &World) -> Vec<Mat4> {
        let mut palette = Vec::with_capacity(self.joints.len());
        for (idx, &joint_node) in self.joints.iter().enumerate() {
            let joint_world = world.world_matrix(joint_node).unwrap_or(Mat4::IDENTITY);
            let ibm = self
                .inverse_bind_matrices
                .get(idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            palette.push(joint_world * ibm);
        }
        palette
    }

    /// Computes the mesh-local glTF 2.0 joint matrix palette:
    /// `inverse(mesh_world) * world_joint[i] * ibm[i]`.
    ///
    /// Use this when the skinned mesh node (or its ancestor root) has a non-identity world
    /// transform so the renderer's `model` matrix does not apply root translation/rotation twice.
    pub fn compute_joint_palette_for_mesh(
        &self,
        world: &World,
        mesh_node: NodeHandle,
    ) -> Vec<Mat4> {
        let inv_mesh = world
            .world_matrix(mesh_node)
            .map_or(Mat4::IDENTITY, |m| m.inverse());
        let mut palette = Vec::with_capacity(self.joints.len());
        for (idx, &joint_node) in self.joints.iter().enumerate() {
            let joint_world = world.world_matrix(joint_node).unwrap_or(Mat4::IDENTITY);
            let ibm = self
                .inverse_bind_matrices
                .get(idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            palette.push(inv_mesh * joint_world * ibm);
        }
        palette
    }
}

/// Applies a joint matrix palette to a bind-pose [`MeshData`] and bumps `out_mesh.revision`
/// so `holo3-render` seamlessly streams the deformed mesh on all tiers (WebGPU, WebGL2, Headless).
pub fn apply_skinning_to_mesh(
    bind_mesh: &MeshData,
    influences: &[SkinInfluence],
    palette: &[Mat4],
    out_mesh: &mut MeshData,
) {
    let (Some(src_lod), Some(dst_lod)) = (bind_mesh.lods.first(), out_mesh.lods.first_mut()) else {
        return;
    };
    if src_lod.vertices.len() != dst_lod.vertices.len() {
        dst_lod.vertices.clone_from(&src_lod.vertices);
    }

    let mut bounds = Aabb::EMPTY;
    for (idx, (src_v, dst_v)) in src_lod
        .vertices
        .iter()
        .zip(dst_lod.vertices.iter_mut())
        .enumerate()
    {
        let Some(inf) = influences.get(idx) else {
            *dst_v = *src_v;
            bounds.expand_point(Vec3::from_array(dst_v.position));
            continue;
        };

        let mut skin_mat = Mat4::ZERO;
        for slot in 0..4 {
            let w = inf.weights[slot];
            if w > 1e-6
                && let Some(&m) = palette.get(inf.joints[slot] as usize)
            {
                skin_mat += m * w;
            }
        }

        let pos = skin_mat.transform_point3(Vec3::from_array(src_v.position));
        let norm = skin_mat
            .transform_vector3(Vec3::from_array(src_v.normal))
            .normalize_or(Vec3::Y);
        let tan = skin_mat
            .transform_vector3(Vec3::new(
                src_v.tangent[0],
                src_v.tangent[1],
                src_v.tangent[2],
            ))
            .normalize_or(Vec3::X);

        dst_v.position = pos.to_array();
        dst_v.normal = norm.to_array();
        dst_v.tangent = [tan.x, tan.y, tan.z, src_v.tangent[3]];
        bounds.expand_point(pos);
    }

    if bounds.is_valid() {
        out_mesh.bounds = bounds;
        out_mesh.bounding_sphere = BoundingSphere::from_aabb(&bounds);
    }
    out_mesh.revision = out_mesh.revision.wrapping_add(1);
}

/// Applies additive morph target deltas weighted by `weights` onto `base_mesh` into `out_mesh`.
pub fn apply_morph_targets(
    base_mesh: &MeshData,
    targets: &[MorphTargetData],
    weights: &[f32],
    out_mesh: &mut MeshData,
) {
    let (Some(src_lod), Some(dst_lod)) = (base_mesh.lods.first(), out_mesh.lods.first_mut()) else {
        return;
    };
    dst_lod.vertices.clone_from(&src_lod.vertices);

    for (target, &weight) in targets.iter().zip(weights.iter()) {
        if weight.abs() <= 1e-6 {
            continue;
        }
        for (i, dst_v) in dst_lod.vertices.iter_mut().enumerate() {
            if let Some(&dp) = target.position_deltas.get(i) {
                dst_v.position[0] += dp[0] * weight;
                dst_v.position[1] += dp[1] * weight;
                dst_v.position[2] += dp[2] * weight;
            }
            if let Some(&dn) = target.normal_deltas.get(i) {
                let n = Vec3::from_array(dst_v.normal) + Vec3::from_array(dn) * weight;
                dst_v.normal = n.normalize_or(Vec3::Y).to_array();
            }
        }
    }

    let bounds = Aabb::from_points(
        dst_lod
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.position)),
    );
    if bounds.is_valid() {
        out_mesh.bounds = bounds;
        out_mesh.bounding_sphere = BoundingSphere::from_aabb(&bounds);
    }
    out_mesh.revision = out_mesh.revision.wrapping_add(1);
}

/// Active playback state for one animation clip.
#[derive(Debug, Clone, Copy)]
struct PlaybackState {
    clip_index: usize,
    time: f32,
    speed: f32,
    looping: bool,
}

/// Cross-fade transition between a previous clip and a target clip.
#[derive(Debug, Clone, Copy)]
struct BlendTransition {
    from: PlaybackState,
    elapsed: f32,
    duration: f32,
}

/// Animation mixer and state controller supporting keyframe evaluation and smooth cross-fade blending.
#[derive(Debug, Clone)]
pub struct AnimationMixer {
    clips: Vec<GltfAnimationClip>,
    node_map: Vec<NodeHandle>,
    active: Option<PlaybackState>,
    transition: Option<BlendTransition>,
}

impl AnimationMixer {
    /// Creates an animation mixer bound to imported glTF `clips` and `node_map`.
    pub fn new(clips: Vec<GltfAnimationClip>, node_map: Vec<NodeHandle>) -> Self {
        let active = if clips.is_empty() {
            None
        } else {
            Some(PlaybackState {
                clip_index: 0,
                time: 0.0,
                speed: 1.0,
                looping: true,
            })
        };
        Self {
            clips,
            node_map,
            active,
            transition: None,
        }
    }

    /// Starts playing clip `clip_index` immediately.
    pub fn play(&mut self, clip_index: usize, looping: bool) {
        if clip_index < self.clips.len() {
            self.active = Some(PlaybackState {
                clip_index,
                time: 0.0,
                speed: 1.0,
                looping,
            });
            self.transition = None;
        }
    }

    /// Smoothly cross-fades from the currently playing clip into `target_clip` over `duration_seconds`.
    pub fn crossfade_to(&mut self, target_clip: usize, duration_seconds: f32, looping: bool) {
        if target_clip >= self.clips.len() {
            return;
        }
        if let Some(prev) = self.active
            && duration_seconds > 1e-4
        {
            self.transition = Some(BlendTransition {
                from: prev,
                elapsed: 0.0,
                duration: duration_seconds,
            });
            self.active = Some(PlaybackState {
                clip_index: target_clip,
                time: 0.0,
                speed: 1.0,
                looping,
            });
        } else {
            self.play(target_clip, looping);
        }
    }

    /// Sets playback speed multiplier on the active clip.
    pub fn set_speed(&mut self, speed: f32) {
        if let Some(active) = &mut self.active {
            active.speed = speed;
        }
    }

    /// Returns the active clip index and playback timestamp in seconds.
    pub fn active_state(&self) -> Option<(usize, f32)> {
        self.active.map(|s| (s.clip_index, s.time))
    }

    /// Advances playback by `dt` seconds and applies evaluated (and blended) transforms into `world`.
    pub fn update(&mut self, world: &mut World, dt: f32) {
        let Some(active) = &mut self.active else {
            return;
        };
        let Some(active_clip) = self.clips.get(active.clip_index) else {
            return;
        };
        advance_state(active, active_clip.duration, dt);

        let mut target_pose: HashMap<usize, Transform> = HashMap::new();
        sample_clip_into(
            active_clip,
            active.time,
            world,
            &self.node_map,
            &mut target_pose,
        );

        if let Some(mut trans) = self.transition {
            trans.elapsed += dt.max(0.0);
            if trans.elapsed >= trans.duration {
                self.transition = None;
            } else {
                if let Some(from_clip) = self.clips.get(trans.from.clip_index) {
                    advance_state(&mut trans.from, from_clip.duration, dt);
                    let mut from_pose: HashMap<usize, Transform> = HashMap::new();
                    sample_clip_into(
                        from_clip,
                        trans.from.time,
                        world,
                        &self.node_map,
                        &mut from_pose,
                    );
                    let weight = (trans.elapsed / trans.duration).clamp(0.0, 1.0);
                    for (node_idx, from_t) in from_pose {
                        let to_t = target_pose.get(&node_idx).copied().unwrap_or_else(|| {
                            self.node_map
                                .get(node_idx)
                                .and_then(|&h| world.transform(h).ok())
                                .unwrap_or(Transform::IDENTITY)
                        });
                        target_pose.insert(node_idx, from_t.lerp(&to_t, weight));
                    }
                }
                self.transition = Some(trans);
            }
        }

        for (node_idx, transform) in target_pose {
            if let Some(&handle) = self.node_map.get(node_idx) {
                let _ = world.set_transform(handle, transform);
            }
        }
    }
}

fn advance_state(state: &mut PlaybackState, duration: f32, dt: f32) {
    if duration <= 1e-6 {
        state.time = 0.0;
        return;
    }
    state.time += dt * state.speed;
    if state.looping {
        state.time = state.time.rem_euclid(duration);
    } else {
        state.time = state.time.clamp(0.0, duration);
    }
}

fn sample_clip_into(
    clip: &GltfAnimationClip,
    time: f32,
    world: &World,
    node_map: &[NodeHandle],
    out_pose: &mut HashMap<usize, Transform>,
) {
    for channel in &clip.channels {
        let base_t = out_pose
            .get(&channel.target_node)
            .copied()
            .unwrap_or_else(|| {
                node_map
                    .get(channel.target_node)
                    .and_then(|&h| world.transform(h).ok())
                    .unwrap_or(Transform::IDENTITY)
            });

        let mut updated = base_t;
        if let Some((k0, k1, alpha, dt_span)) = find_keyframe_bracket(&channel.timestamps, time) {
            match &channel.outputs {
                GltfChannelOutputs::Translations(vals) => {
                    if let Some(v) =
                        sample_vec3(vals, channel.interpolation, k0, k1, alpha, dt_span)
                    {
                        updated.position = v;
                    }
                }
                GltfChannelOutputs::Scales(vals) => {
                    if let Some(v) =
                        sample_vec3(vals, channel.interpolation, k0, k1, alpha, dt_span)
                    {
                        updated.scale = v;
                    }
                }
                GltfChannelOutputs::Rotations(vals) => {
                    if let Some(q) =
                        sample_quat(vals, channel.interpolation, k0, k1, alpha, dt_span)
                    {
                        updated.rotation = q;
                    }
                }
                GltfChannelOutputs::MorphWeights(_) => {}
            }
        }
        out_pose.insert(channel.target_node, updated);
    }
}

fn find_keyframe_bracket(times: &[f32], time: f32) -> Option<(usize, usize, f32, f32)> {
    if times.is_empty() {
        return None;
    }
    if times.len() == 1 || time <= times[0] {
        return Some((0, 0, 0.0, 0.0));
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return Some((last, last, 0.0, 0.0));
    }
    let next = times.partition_point(|&t| t <= time).clamp(1, last);
    let prev = next - 1;
    let t0 = times[prev];
    let t1 = times[next];
    let span = (t1 - t0).max(1e-6);
    let alpha = ((time - t0) / span).clamp(0.0, 1.0);
    Some((prev, next, alpha, span))
}

fn sample_vec3(
    values: &[Vec3],
    interp: GltfInterpolation,
    k0: usize,
    k1: usize,
    t: f32,
    dt_span: f32,
) -> Option<Vec3> {
    match interp {
        GltfInterpolation::Step => values.get(k0).copied(),
        GltfInterpolation::Linear => {
            let a = *values.get(k0)?;
            let b = *values.get(k1)?;
            Some(a.lerp(b, t))
        }
        GltfInterpolation::CubicSpline => {
            // CubicSpline stores triplets [in_tangent, value, out_tangent] per keyframe.
            let v0 = *values.get(k0 * 3 + 1)?;
            let b0 = *values.get(k0 * 3 + 2)?;
            let a1 = *values.get(k1 * 3)?;
            let v1 = *values.get(k1 * 3 + 1)?;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            Some(v0 * h00 + b0 * (h10 * dt_span) + v1 * h01 + a1 * (h11 * dt_span))
        }
    }
}

fn sample_quat(
    values: &[Quat],
    interp: GltfInterpolation,
    k0: usize,
    k1: usize,
    t: f32,
    dt_span: f32,
) -> Option<Quat> {
    let norm_q = |q: Quat| {
        let len = q.length();
        if len.is_finite() && len > 1e-6 {
            q * (1.0 / len)
        } else {
            Quat::IDENTITY
        }
    };
    match interp {
        GltfInterpolation::Step => values.get(k0).copied().map(norm_q),
        GltfInterpolation::Linear => {
            let a = norm_q(*values.get(k0)?);
            let b = norm_q(*values.get(k1)?);
            Some(a.slerp(b, t))
        }
        GltfInterpolation::CubicSpline => {
            let v0 = *values.get(k0 * 3 + 1)?;
            let b0 = *values.get(k0 * 3 + 2)?;
            let a1 = *values.get(k1 * 3)?;
            let v1 = *values.get(k1 * 3 + 1)?;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = (t3 - 2.0 * t2 + t) * dt_span;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = (t3 - t2) * dt_span;
            let res = Quat::from_xyzw(
                v0.x * h00 + b0.x * h10 + v1.x * h01 + a1.x * h11,
                v0.y * h00 + b0.y * h10 + v1.y * h01 + a1.y * h11,
                v0.z * h00 + b0.z * h10 + v1.z * h01 + a1.z * h11,
                v0.w * h00 + b0.w * h10 + v1.w * h01 + a1.w * h11,
            );
            Some(norm_q(res))
        }
    }
}

/// Convenience helper for sampling a single channel directly in tests or procedural controllers.
pub fn sample_channel_translation(channel: &GltfAnimationChannel, time: f32) -> Option<Vec3> {
    let (k0, k1, alpha, dt_span) = find_keyframe_bracket(&channel.timestamps, time)?;
    match &channel.outputs {
        GltfChannelOutputs::Translations(v) => {
            sample_vec3(v, channel.interpolation, k0, k1, alpha, dt_span)
        }
        _ => None,
    }
}
