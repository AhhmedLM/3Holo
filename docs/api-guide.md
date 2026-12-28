# 3Holo API Guide

This guide covers both the native **Rust API (`holo3`)** and the **TypeScript Web SDK (`@3holo/web`)**.

---

## 1. Quick Start in Rust (~15 Lines)

```rust
use holo3::prelude::*;

fn main() -> Result<()> {
    let mut engine = Engine::headless(1280, 720)?;
    engine.add_sun("Sun", Lux::STUDIO_KEY, Vec3::new(8.0, 12.0, 7.0), Vec3::ZERO)?;
    engine.set_perspective_camera(Vec3::new(0.0, 3.0, 7.5), Vec3::ZERO, 48.0)?;

    let gold = engine.add_pbr_material("Gold", [1.0, 0.78, 0.34, 1.0], 0.96, 0.16)?;
    engine.add_sphere("HeroSphere", 1.0, gold, Transform::from_xyz(0.0, 1.0, 0.0))?;

    let png_bytes = engine.render_png(0.016)?;
    std::fs::write("hello_3holo.png", png_bytes).ok();
    Ok(())
}
```

## 2. Quick Start on the Web (`@3holo/web`)

```ts
import { HoloEngine, OrbitControls } from "@3holo/web";
import { attachStudio } from "@3holo/web/studio"; // Optional & tree-shakeable!

const canvas = document.querySelector<HTMLCanvasElement>("#viewport")!;
const engine = await HoloEngine.create(canvas, {
  loadWebGpu: () => import("/wasm/webgpu/holo3_wasm.js"),
  loadWebGl2: () => import("/wasm/webgl2/holo3_wasm.js"),
});

attachStudio(engine); // Press F1 for UE5-style Profiler, Debug Views, Outliner & .3holo Export

engine.setSkyAtmosphere(30, 42);
engine.addSun("KeySun", 5200, [8, 12, 8]);

const master = engine.createMaterial({ name: "Metal", metallic: 0.95, roughness: 0.18 });
const gold = engine.createMaterialInstance(master, { color: [1.0, 0.78, 0.32, 1.0] });
const orb = engine.spawnSphere("GoldOrb", gold, [0, 1, 0]);

const orbit = new OrbitControls(canvas);
engine.startLoop((_dt, elapsed) => {
  orb.setPosition(0, 1 + Math.sin(elapsed * 2) * 0.25, 0);
  orbit.apply(engine);
});
```

## 3. Core Concepts

### Physical Lighting & Exposure (UE5 Convention)
- **Directional Lights** use **Lux** (`Lux::SUNLIGHT = 100_000`, `Lux::STUDIO_KEY = 5_000`).
- **Point / Spot / Area Lights** use **Lumens** (`Lumens(800)` = 60W bulb, `Lumens(30_000)` = studio key).
- **Color Temperature** uses **Kelvin** (`Kelvin::TUNGSTEN = 2700`, `Kelvin::DAYLIGHT_D65 = 6500`).
- **Camera Exposure** uses **EV100** (`Ev100::SUNNY_DAYLIGHT = 15.0`, `Ev100::STUDIO = 10.0`). Lighting is pre-exposed before entering the HDR buffer to prevent FP16 overflow.

### Automatic GPU Instancing with `MaterialInstance`
Share one `MeshHandle` and one master `MaterialHandle`, then create as many `MaterialInstance` overrides (unique albedo, metallic, roughness, clearcoat) as needed. `holo3-render` packs per-instance transforms and PBR overrides into a single GPU instance buffer and collapses hundreds or thousands of objects into **1 draw call** with zero shader recompilation.

### Batched Command Buffer (`@3holo/web`)
Every call to `node.setPosition(...)`, `node.setRotationEuler(...)`, `engine.setPostProcess(...)`, or `engine.setCameraLookAt(...)` appends to reusable typed arrays (`Uint32Array` + `Float32Array`). At the start of each frame, `engine.renderFrame(dt)` flushes the entire batch across the JS↔WASM boundary in **one single call**.

### `.3holo` Scene Serialization
Save or reload an entire world (hierarchy, transforms, materials, material instances, cameras, lights, environment, and PostFX volume) as portable JSON:
```rust
let json = engine.export_scene_json("ArenaLevel")?;
engine.import_scene_json(&json)?;
```

### Feature Flags (`holo3`)
Keep native and WASM builds lean by selecting only required subsystems:
- `webgpu` (default): Slim WebGPU backend on `wasm32`.
- `webgl`: WebGL2 compatibility backend on `wasm32`.
- `animation`: Skeletal skinning, morph targets, keyframe mixer & cross-fade blending.
- `input`: Unified Keyboard, Mouse, Pointer Lock, Touch, Gamepad, Orbit & FPS controllers.
- `physics`: BVH collision world + `CharacterController`.
- `rapier`: Full rigid-body physics via `rapier3d`.
- `audio`: 3D spatial positional audio + Web Audio API HRTF synthesizer.
