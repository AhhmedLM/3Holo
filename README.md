# 3Holo

**3Holo** is a modern, high-performance, game-ready 3D engine written in **Rust** (`holo3`), built as a next-generation **Three.js alternative for web games** (`@3holo/web` via WebAssembly + WebGPU with WebGL2 fallback), while running from the exact same codebase on **Native Desktop** (Vulkan / Metal / DX12) and **Headless Offscreen** rendering pipelines.

## Highlights

- **Three.js-Simple DX, UE5-Grade Control:** Boot a physically lit PBR scene with shadows and procedural atmosphere in ~15 lines of Rust or TypeScript, while retaining physical lighting & camera units (**Lux**, **Lumens**, **Kelvin**, **EV100**), Render Dependency Graph (**RDG**), `MaterialInstance` zero-recompile overrides, Shader Composer, `.3holo` scene serialization, and the optional tree-shakeable **3Holo Studio** live inspector (`F1`).
- **Zero GC Stutters & Data-Oriented Core:** SIMD math (`glam`), SoA scene graph propagation, SAH-BVH raycasting (`0.59 µs/ray` across 10k nodes), zero-BVH-rebuild dynamic frustum culling, `DynamicInstancedBatch`, skeletal animation, and fixed-timestep physics execute in Rust/WASM.
- **Automatic GPU Instancing & 255-Light Tiled Forward+:** Content-hashed glTF/GLB template caching and `MaterialInstance` overrides automatically merge **1,000+ objects into 1 instanced GPU draw call**, with up to **255 simultaneous dynamic lights** via WebGPU + WebGL2 compatible `16×16` screen-space tiled lighting.
- **Zero GPU Memory Leaks:** Generational `Handle<T>` + `ResourcePool<T>` lifecycle tracking automatically evicts freed meshes and textures — no manual `.dispose()` traps.
- **Lean Dual-WASM Delivery:** `@3holo/web` dynamically detects `navigator.gpu` and streams only the slim **430 KB gzip** (`1.04 MB` raw) `webgpu` WASM binary (saving 56% vs the `webgl2` fallback bundle) with an **8.8 KB gzip** TypeScript SDK.

## Workspace Architecture (V2)

| Crate / Package | Responsibility |
|---|---|
| `crates/holo3-core` | SIMD math (`glam 0.34`), `Transform`, `Ray`, `Aabb`, `BoundingSphere`, `Frustum` (incl. infinite reverse-Z), SAH-BVH, Generational `Arena`/`Handle`, `ResourcePool`, `FixedTimestep`, `EventQueue`, physical units (`Lux`, `Lumens`, `Candela`, `Kelvin`, `Ev100`), `HoloError`. |
| `crates/holo3-world` | CPU-only SoA Scene Graph, cycle-safe intrusive hierarchy, `Layers`, tags, BVH frustum culling & raycasting, Physical Camera & Lights, Physical PBR Material IR + `MaterialInstance` + `MaterialGraph`, CPU `MeshData`/LODs, Environment/PostFX settings, `.3holo` JSON serialization. |
| `crates/holo3-assets` | Procedural geometry (`Box`, `Plane`, `UVSphere`, `Icosphere`, `Cylinder`, `Torus`, smooth normals & Lengyel tangents), PNG/JPEG/HDR codecs, procedural textures, cross-platform async VFS (Memory / Native FS / Web `fetch`), and full **glTF 2.0 / GLB** loader (meshes, PBR materials, textures, skeletons, morph targets, animation clips). |
| `crates/holo3-render` | `wgpu` Render Dependency Graph (RDG), Capability Tiers (`Tier0WebGl2`, `Tier1WebGpu`, `Tier2Native`), Shader Composer, Cook-Torrance PBR + Clearcoat + Analytical IBL, 2048px 3x3 PCF Shadows, Physical Atmosphere Sky + Height Fog, Automatic GPU Instancing, Bright-Pass Bloom + FXAA + AgX/ACES/Reinhard Tone Mapping, UE5 Debug Views, 100k+ GPU Compute Particles, and Headless PNG readback. |
| `crates/holo3-gameplay` | Feature-gated Skeletal Skinning + Morph Targets + Step/Linear/CubicSpline `AnimationMixer` with cross-fade blending, unified `InputState` + `OrbitController` + `FirstPersonController`, BVH `PhysicsWorld` + `CharacterController` + optional `rapier3d` bridge, and 3D Spatial Positional Audio + Web Audio API HRTF synth. |
| `crates/holo3` | Unified ergonomic public facade crate (~15 lines to render a lit PBR scene) + runnable native examples & benchmark suite. |
| `crates/holo3-wasm` | `wasm-bindgen` bridge with zero-copy Batched Command Buffer (`Uint32Array` + `Float32Array`) and Dual-WASM (`webgpu` / `webgl`) feature profiles. |
| `packages/3holo-web` | Strongly typed `@3holo/web` TypeScript SDK, Dual-WASM Dynamic Loader, `OrbitControls`, and opt-in tree-shakeable `@3holo/web/studio` live UE5-style overlay. |
| `examples/web-playground` | Interactive WebGPU/WebGL2 playground featuring **PBR Showcase**, **Animated GLB Character**, **65k GPU Particles**, **Crystal Collector 3D** playable mini-game, and live **3Holo Studio (`F1`)**. |

## Quick Commands

```bash
# Run strict Rust quality checks & full test suite (including headless Lavapipe GPU renders)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# Render 1280x720 HD showcase PNGs natively (no display required)
cargo run -p holo3 --example pbr_showcase
cargo run -p holo3 --example gltf_character
cargo run -p holo3 --example gpu_particles_100k
cargo run -p holo3 --example bench_suite

# Build optimized Dual-WASM bundles (WebGPU slim + WebGL2 fallback)
./scripts/build-wasm.sh

# Run interactive Web Playground & Crystal Collector 3D game
npm --prefix packages/3holo-web install && npm --prefix packages/3holo-web run build
npm --prefix examples/web-playground install && npm --prefix examples/web-playground run dev
```

## Documentation

- [Architecture V2](docs/architecture.md)
- [API Guide (Rust & TypeScript)](docs/api-guide.md)
- [Migrating from Three.js](docs/migrating-from-threejs.md)
- [Benchmarks & Bundle Metrics](docs/benchmarks.md)

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
