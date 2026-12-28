//! 3D spatial positional audio engine with distance attenuation, stereo panning,
//! Doppler pitch shift, and Web Audio API HRTF synthesis on `wasm32`.

use holo3_core::{Arena, Handle, Result, Transform, Vec3};
use serde::{Deserialize, Serialize};

/// Distance rolloff model matching OpenAL and the Web Audio API `PannerNode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DistanceModel {
    /// Realistic inverse distance law: `ref / (ref + rolloff * (d - ref))`.
    #[default]
    Inverse,
    /// Linear ramp from `1.0` at `ref_distance` down to `0.0` at `max_distance`.
    Linear,
    /// Exponential decay `(d / ref)^(-rolloff)`.
    Exponential,
}

/// Active audio listener pose (typically synced to the active camera node).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioListener {
    /// World-space ear position.
    pub position: Vec3,
    /// Unit forward gaze vector.
    pub forward: Vec3,
    /// Unit up vector.
    pub up: Vec3,
    /// Listener linear velocity (`m/s`) for Doppler computation.
    pub velocity: Vec3,
}

impl Default for AudioListener {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
        }
    }
}

impl AudioListener {
    /// Builds an [`AudioListener`] from a camera [`Transform`].
    pub fn from_transform(transform: &Transform, velocity: Vec3) -> Self {
        Self {
            position: transform.position,
            forward: transform.forward(),
            up: transform.up(),
            velocity,
        }
    }

    /// Listener right ear unit vector (`forward.cross(up)`).
    #[inline]
    pub fn right(&self) -> Vec3 {
        self.forward.cross(self.up).normalize_or(Vec3::X)
    }
}

/// Positional 3D audio source attached to a world location.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSource {
    /// Logical clip identifier or sound preset name.
    pub clip: String,
    /// World-space source coordinates.
    pub position: Vec3,
    /// Linear velocity (`m/s`) for Doppler pitch shift.
    pub velocity: Vec3,
    /// Base volume gain in `[0.0, 4.0]`.
    pub volume: f32,
    /// Reference distance where attenuation equals `1.0`.
    pub ref_distance: f32,
    /// Maximum audible distance in meters.
    pub max_distance: f32,
    /// Rolloff slope multiplier.
    pub rolloff: f32,
    /// Attenuation model.
    pub distance_model: DistanceModel,
    /// Whether playback loops.
    pub looping: bool,
    /// Whether this source is actively playing.
    pub playing: bool,
}

impl AudioSource {
    /// Creates a new positional 3D sound source at `position`.
    pub fn new(clip: impl Into<String>, position: Vec3) -> Self {
        Self {
            clip: clip.into(),
            position,
            velocity: Vec3::ZERO,
            volume: 1.0,
            ref_distance: 1.5,
            max_distance: 45.0,
            rolloff: 1.0,
            distance_model: DistanceModel::Inverse,
            looping: false,
            playing: true,
        }
    }
}

/// Strongly typed generational handle to an [`AudioSource`].
pub type AudioSourceHandle = Handle<AudioSource>;

/// Computed stereo spatialization parameters for one active source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialMix {
    /// Left ear output gain `[0.0, ...]`.
    pub left_gain: f32,
    /// Right ear output gain `[0.0, ...]`.
    pub right_gain: f32,
    /// Combined distance-attenuated gain.
    pub attenuation: f32,
    /// Stereo pan in `[-1.0 (full left), +1.0 (full right)]`.
    pub pan: f32,
    /// Doppler pitch ratio (`1.0` = neutral).
    pub doppler_pitch: f32,
}

/// Cross-platform 3D spatial positional audio mixer (pairs with Web Audio API on `wasm32`).
#[derive(Debug, Clone, Default)]
pub struct SpatialAudioEngine {
    /// Global master volume multiplier `[0.0, 2.0]`.
    pub master_volume: f32,
    /// Speed of sound in `m/s` (default `343.0`).
    pub speed_of_sound: f32,
    /// Current listener orientation & position.
    pub listener: AudioListener,
    sources: Arena<AudioSource>,
}

impl SpatialAudioEngine {
    /// Creates a new spatial audio engine with unit master volume.
    pub fn new() -> Self {
        Self {
            master_volume: 1.0,
            speed_of_sound: 343.0,
            listener: AudioListener::default(),
            sources: Arena::new(),
        }
    }

    /// Registers a positional sound source and returns its generational handle.
    pub fn add_source(&mut self, source: AudioSource) -> Result<AudioSourceHandle> {
        self.sources.insert(source)
    }

    /// Fetches a mutable reference to a live audio source.
    pub fn source_mut(&mut self, handle: AudioSourceHandle) -> Option<&mut AudioSource> {
        self.sources.get_mut(handle)
    }

    /// Removes a sound source cleanly.
    pub fn remove_source(&mut self, handle: AudioSourceHandle) -> Option<AudioSource> {
        self.sources.remove(handle)
    }

    /// Computes equal-power stereo panning, distance attenuation, and Doppler pitch for `handle`.
    pub fn evaluate_mix(&self, handle: AudioSourceHandle) -> Option<SpatialMix> {
        let src = self.sources.get(handle)?;
        if !src.playing {
            return Some(SpatialMix {
                left_gain: 0.0,
                right_gain: 0.0,
                attenuation: 0.0,
                pan: 0.0,
                doppler_pitch: 1.0,
            });
        }

        let to_source = src.position - self.listener.position;
        let dist = to_source.length();
        let dir = if dist > 1e-5 {
            to_source / dist
        } else {
            self.listener.forward
        };

        let ref_d = src.ref_distance.max(0.01);
        let max_d = src.max_distance.max(ref_d + 0.01);
        let d_clamped = dist.clamp(ref_d, max_d);

        let attenuation = match src.distance_model {
            DistanceModel::Inverse => ref_d / (ref_d + src.rolloff * (d_clamped - ref_d)).max(1e-5),
            DistanceModel::Linear => {
                1.0 - src.rolloff * ((d_clamped - ref_d) / (max_d - ref_d)).clamp(0.0, 1.0)
            }
            DistanceModel::Exponential => (d_clamped / ref_d).powf(-src.rolloff),
        }
        .clamp(0.0, 1.0);

        let pan = dir.dot(self.listener.right()).clamp(-1.0, 1.0);
        // Constant-power stereo pan law
        let angle = (pan + 1.0) * core::f32::consts::FRAC_PI_4;
        let gain = attenuation * src.volume.max(0.0) * self.master_volume.max(0.0);
        let left_gain = gain * angle.cos();
        let right_gain = gain * angle.sin();

        // Doppler shift along line of sight
        let c = self.speed_of_sound.max(10.0);
        let v_listener = self.listener.velocity.dot(dir).clamp(-c * 0.5, c * 0.5);
        let v_source = src.velocity.dot(dir).clamp(-c * 0.5, c * 0.5);
        let doppler_pitch = ((c + v_listener) / (c + v_source)).clamp(0.5, 2.0);

        Some(SpatialMix {
            left_gain,
            right_gain,
            attenuation,
            pan,
            doppler_pitch,
        })
    }
}

/// Web Audio API 3D HRTF sound synthesizer for zero-dependency spatial SFX on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub struct WebSpatialAudio {
    ctx: web_sys::AudioContext,
}

#[cfg(target_arch = "wasm32")]
impl WebSpatialAudio {
    /// Initializes a browser `AudioContext` (call on first user gesture).
    pub fn new() -> Result<Self> {
        let ctx = web_sys::AudioContext::new().map_err(|e| {
            holo3_core::HoloError::Serialization(format!("Web AudioContext init failed: {e:?}"))
        })?;
        Ok(Self { ctx })
    }

    /// Plays a spatialized 3D synth chime at `pos` relative to `listener` using Web Audio `PannerNode` HRTF.
    pub fn play_spatial_chime(
        &self,
        listener: &AudioListener,
        pos: Vec3,
        freq_hz: f32,
        duration_s: f32,
    ) -> Result<()> {
        let audio_listener = self.ctx.listener();
        audio_listener.set_position(
            f64::from(listener.position.x),
            f64::from(listener.position.y),
            f64::from(listener.position.z),
        );
        audio_listener.set_orientation(
            f64::from(listener.forward.x),
            f64::from(listener.forward.y),
            f64::from(listener.forward.z),
            f64::from(listener.up.x),
            f64::from(listener.up.y),
            f64::from(listener.up.z),
        );

        let panner = self.ctx.create_panner().map_err(|e| {
            holo3_core::HoloError::Serialization(format!("create_panner failed: {e:?}"))
        })?;
        panner.set_panning_model(web_sys::PanningModelType::Hrtf);
        panner.set_distance_model(web_sys::DistanceModelType::Inverse);
        panner.set_position(f64::from(pos.x), f64::from(pos.y), f64::from(pos.z));

        let gain = self.ctx.create_gain().map_err(|e| {
            holo3_core::HoloError::Serialization(format!("create_gain failed: {e:?}"))
        })?;
        let now = self.ctx.current_time();
        let _ = gain.gain().set_value_at_time(0.22, now);
        let _ = gain
            .gain()
            .exponential_ramp_to_value_at_time(0.001, now + f64::from(duration_s.max(0.05)));

        let osc = self.ctx.create_oscillator().map_err(|e| {
            holo3_core::HoloError::Serialization(format!("create_oscillator failed: {e:?}"))
        })?;
        osc.set_type(web_sys::OscillatorType::Triangle);
        osc.frequency().set_value(freq_hz);

        let _ = osc.connect_with_audio_node(&gain);
        let _ = gain.connect_with_audio_node(&panner);
        let _ = panner.connect_with_audio_node(&self.ctx.destination());
        let _ = osc.start();
        let _ = osc.stop_with_when(now + f64::from(duration_s.max(0.05)) + 0.02);
        Ok(())
    }
}
