//! Unified Keyboard, Mouse, Pointer Lock (FPS), Multi-Touch, and Gamepad input state
//! plus ergonomic `OrbitController` and `FirstPersonController`.

use std::collections::HashSet;

use holo3_core::{Quat, Transform, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Cross-platform keyboard key codes matching browser `KeyboardEvent.code` and desktop `winit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    /// `W` key.
    KeyW,
    /// `A` key.
    KeyA,
    /// `S` key.
    KeyS,
    /// `D` key.
    KeyD,
    /// `Q` key.
    KeyQ,
    /// `E` key.
    KeyE,
    /// `R` key.
    KeyR,
    /// `F` key.
    KeyF,
    /// Spacebar.
    Space,
    /// Left Shift.
    ShiftLeft,
    /// Left Control.
    ControlLeft,
    /// Escape key.
    Escape,
    /// `F1` key (default 3Holo Studio overlay toggle).
    F1,
    /// Arrow Up.
    ArrowUp,
    /// Arrow Down.
    ArrowDown,
    /// Arrow Left.
    ArrowLeft,
    /// Arrow Right.
    ArrowRight,
    /// Digit `0`..`9` (e.g. Studio debug buffer shortcuts).
    Digit(u8),
}

/// Mouse button identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MouseButton {
    /// Primary left mouse button.
    Left,
    /// Secondary right mouse button.
    Right,
    /// Middle wheel button.
    Middle,
}

/// Active touch contact point on mobile / tablet touchscreens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TouchPoint {
    /// Platform touch identifier.
    pub id: u64,
    /// Current screen position in logical pixels.
    pub position: Vec2,
    /// Frame displacement in logical pixels.
    pub delta: Vec2,
}

/// Standard dual-stick gamepad state (Web Gamepad API & native mapping).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GamepadState {
    /// Whether this gamepad slot is connected.
    pub connected: bool,
    /// Left stick `(x, y)` in `[-1, 1]`.
    pub left_stick: Vec2,
    /// Right stick `(x, y)` in `[-1, 1]`.
    pub right_stick: Vec2,
    /// Left analog trigger in `[0, 1]`.
    pub left_trigger: f32,
    /// Right analog trigger in `[0, 1]`.
    pub right_trigger: f32,
    /// South face button (`A` / Cross).
    pub button_south: bool,
    /// East face button (`B` / Circle).
    pub button_east: bool,
}

/// Unified per-frame input snapshot shared across Native Desktop and Web/WASM.
#[derive(Debug, Clone, Default)]
pub struct InputState {
    keys_down: HashSet<KeyCode>,
    keys_pressed: HashSet<KeyCode>,
    keys_released: HashSet<KeyCode>,
    mouse_down: HashSet<MouseButton>,
    mouse_position: Vec2,
    mouse_delta: Vec2,
    scroll_delta: Vec2,
    pointer_locked: bool,
    touches: Vec<TouchPoint>,
    gamepads: [GamepadState; 4],
}

impl InputState {
    /// Creates an empty input state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears transient per-frame edge states (`just_pressed`, `just_released`, mouse/scroll deltas).
    /// Call once at the end of every rendered frame.
    pub fn end_frame(&mut self) {
        self.keys_pressed.clear();
        self.keys_released.clear();
        self.mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
        for touch in &mut self.touches {
            touch.delta = Vec2::ZERO;
        }
    }

    /// Feeds a key-down event.
    pub fn on_key_down(&mut self, key: KeyCode) {
        if self.keys_down.insert(key) {
            self.keys_pressed.insert(key);
        }
    }

    /// Feeds a key-up event.
    pub fn on_key_up(&mut self, key: KeyCode) {
        if self.keys_down.remove(&key) {
            self.keys_released.insert(key);
        }
    }

    /// Feeds a mouse button press/release.
    pub fn on_mouse_button(&mut self, button: MouseButton, down: bool) {
        if down {
            self.mouse_down.insert(button);
        } else {
            self.mouse_down.remove(&button);
        }
    }

    /// Feeds pointer movement (both absolute position and relative movement delta for Pointer Lock).
    pub fn on_mouse_move(&mut self, position: Vec2, delta: Vec2) {
        self.mouse_position = position;
        self.mouse_delta += delta;
    }

    /// Feeds scroll wheel delta.
    pub fn on_scroll(&mut self, delta: Vec2) {
        self.scroll_delta += delta;
    }

    /// Sets Pointer Lock (FPS mouse capture) status.
    pub fn set_pointer_locked(&mut self, locked: bool) {
        self.pointer_locked = locked;
    }

    /// Updates or inserts a multi-touch contact point.
    pub fn on_touch_move(&mut self, id: u64, position: Vec2) {
        if let Some(t) = self.touches.iter_mut().find(|t| t.id == id) {
            t.delta += position - t.position;
            t.position = position;
        } else {
            self.touches.push(TouchPoint {
                id,
                position,
                delta: Vec2::ZERO,
            });
        }
    }

    /// Removes a ended touch contact.
    pub fn on_touch_end(&mut self, id: u64) {
        self.touches.retain(|t| t.id != id);
    }

    /// Updates gamepad slot `index` (`0..4`).
    pub fn set_gamepad(&mut self, index: usize, state: GamepadState) {
        if let Some(slot) = self.gamepads.get_mut(index) {
            *slot = state;
        }
    }

    /// Returns `true` while `key` is held down.
    #[inline]
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    /// Returns `true` only on the frame `key` transitioned from up to down.
    #[inline]
    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_pressed.contains(&key)
    }

    /// Returns `true` only on the frame `key` transitioned from down to up.
    #[inline]
    pub fn is_key_just_released(&self, key: KeyCode) -> bool {
        self.keys_released.contains(&key)
    }

    /// Returns `true` while `button` is pressed.
    #[inline]
    pub fn is_mouse_down(&self, button: MouseButton) -> bool {
        self.mouse_down.contains(&button)
    }

    /// Returns current pointer position in logical pixels.
    #[inline]
    pub const fn mouse_position(&self) -> Vec2 {
        self.mouse_position
    }

    /// Returns accumulated pointer delta for this frame.
    #[inline]
    pub const fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Returns accumulated scroll delta for this frame.
    #[inline]
    pub const fn scroll_delta(&self) -> Vec2 {
        self.scroll_delta
    }

    /// Returns `true` when FPS Pointer Lock is active.
    #[inline]
    pub const fn is_pointer_locked(&self) -> bool {
        self.pointer_locked
    }

    /// Returns all active touch points.
    #[inline]
    pub fn touches(&self) -> &[TouchPoint] {
        &self.touches
    }

    /// Returns gamepad state for slot `index` (`0..4`).
    #[inline]
    pub fn gamepad(&self, index: usize) -> Option<&GamepadState> {
        self.gamepads.get(index)
    }

    /// Computes a normalized 2D movement axis `(right, forward)` combining WASD, arrows, and gamepad 0.
    pub fn movement_axis(&self) -> Vec2 {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        if self.is_key_down(KeyCode::KeyD) || self.is_key_down(KeyCode::ArrowRight) {
            x += 1.0;
        }
        if self.is_key_down(KeyCode::KeyA) || self.is_key_down(KeyCode::ArrowLeft) {
            x -= 1.0;
        }
        if self.is_key_down(KeyCode::KeyW) || self.is_key_down(KeyCode::ArrowUp) {
            y += 1.0;
        }
        if self.is_key_down(KeyCode::KeyS) || self.is_key_down(KeyCode::ArrowDown) {
            y -= 1.0;
        }
        if self.gamepads[0].connected {
            let stick = self.gamepads[0].left_stick;
            if stick.length() > 0.12 {
                x += stick.x;
                y -= stick.y;
            }
        }
        let v = Vec2::new(x, y);
        if v.length_squared() > 1.0 {
            v.normalize()
        } else {
            v
        }
    }
}

/// Three.js-style damped spherical orbit camera controller.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OrbitController {
    /// Look-at focus target in world space.
    pub target: Vec3,
    /// Distance from `target` in meters.
    pub distance: f32,
    /// Azimuth angle around `+Y` in radians.
    pub yaw: f32,
    /// Elevation angle from the XZ plane in radians (clamped inside `(-PI/2, PI/2)`).
    pub pitch: f32,
    /// Minimum allowed orbit radius.
    pub min_distance: f32,
    /// Maximum allowed orbit radius.
    pub max_distance: f32,
    /// Pointer drag rotation speed (radians per pixel).
    pub rotate_speed: f32,
    /// Scroll wheel zoom sensitivity.
    pub zoom_speed: f32,
}

impl Default for OrbitController {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 7.5,
            yaw: 0.45,
            pitch: 0.35,
            min_distance: 1.0,
            max_distance: 100.0,
            rotate_speed: 0.006,
            zoom_speed: 0.12,
        }
    }
}

impl OrbitController {
    /// Updates yaw, pitch, pan, and zoom from `input` and returns the resulting camera [`Transform`].
    pub fn update(&mut self, input: &InputState) -> Transform {
        if input.is_mouse_down(MouseButton::Left) {
            self.yaw -= input.mouse_delta().x * self.rotate_speed;
            self.pitch =
                (self.pitch + input.mouse_delta().y * self.rotate_speed).clamp(-1.45, 1.45);
        } else if let Some(touch) = input.touches().first() {
            self.yaw -= touch.delta.x * self.rotate_speed;
            self.pitch = (self.pitch + touch.delta.y * self.rotate_speed).clamp(-1.45, 1.45);
        }

        if input.is_mouse_down(MouseButton::Right) {
            let transform = self.to_transform();
            let pan_scale = self.distance * 0.0018;
            self.target -= transform.right() * (input.mouse_delta().x * pan_scale);
            self.target += transform.up() * (input.mouse_delta().y * pan_scale);
        }

        let scroll = input.scroll_delta().y;
        if scroll.abs() > 1e-4 {
            let factor = (1.0 + scroll * self.zoom_speed * 0.01).clamp(0.5, 2.0);
            self.distance = (self.distance * factor).clamp(self.min_distance, self.max_distance);
        }

        self.to_transform()
    }

    /// Evaluates the world-space camera [`Transform`] for the current spherical coordinates.
    pub fn to_transform(&self) -> Transform {
        let cos_p = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cos_p * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cos_p * self.yaw.cos(),
        );
        Transform::from_position(self.target + offset).looking_at(self.target, Vec3::Y)
    }
}

/// First-person Pointer-Lock camera & movement controller (WASD + Mouse look).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FirstPersonController {
    /// Eye position in world space.
    pub position: Vec3,
    /// Yaw around `+Y` in radians.
    pub yaw: f32,
    /// Pitch around local `+X` in radians.
    pub pitch: f32,
    /// Walking speed in meters per second.
    pub move_speed: f32,
    /// Mouse look sensitivity in radians per pixel.
    pub look_sensitivity: f32,
}

impl Default for FirstPersonController {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 1.7, 5.0),
            yaw: 0.0,
            pitch: 0.0,
            move_speed: 6.0,
            look_sensitivity: 0.0025,
        }
    }
}

impl FirstPersonController {
    /// Updates look orientation and horizontal/vertical fly movement, returning the camera [`Transform`].
    pub fn update(&mut self, input: &InputState, dt: f32) -> Transform {
        if input.is_pointer_locked() || input.is_mouse_down(MouseButton::Right) {
            self.yaw -= input.mouse_delta().x * self.look_sensitivity;
            self.pitch =
                (self.pitch - input.mouse_delta().y * self.look_sensitivity).clamp(-1.5, 1.5);
        }

        let rot = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let forward = (Quat::from_rotation_y(self.yaw) * Vec3::NEG_Z).normalize();
        let right = (Quat::from_rotation_y(self.yaw) * Vec3::X).normalize();

        let axis = input.movement_axis();
        let speed = if input.is_key_down(KeyCode::ShiftLeft) {
            self.move_speed * 1.8
        } else {
            self.move_speed
        };
        self.position += (right * axis.x + forward * axis.y) * (speed * dt.max(0.0));

        Transform::from_trs(self.position, rot, Vec3::ONE)
    }
}
