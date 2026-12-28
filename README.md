# 3Holo

**3Holo** is a modern, high-performance, game-ready 3D engine written in **Rust** (`holo3`), designed as a next-generation **Three.js alternative for web games** (`@3holo/web` via WebAssembly + WebGPU with WebGL2 fallback), while running from the exact same codebase on **Native Desktop** (Vulkan / Metal / DX12) and **Headless Offscreen** pipelines.

## Why 3Holo?

- **Three.js-Simple DX, UE5-Grade Control:** Boot a physically lit PBR scene in ~20 lines of Rust or TypeScript, while retaining layered engine control: physical lighting & camera units (Lux, Lumens, Kelvin, EV100), Render Graph (RDG), Material Instances & Shader Composer, `.3holo` scene serialization, and an optional live **3Holo Studio** inspector overlay.
- **Zero GC Stutters & Data-Oriented Core:** Math, scene hierarchy propagation, SAH-BVH spatial queries, frustum culling, and fixed-timestep simulation run in Rust using Structure-of-Arrays (SoA) storage and generational arena handles.
- **Zero GPU Memory Leaks:** Generational `Handle<T>` + `ResourcePool<T>` lifecycle management eliminates manual `.dispose()` traps.
- **Capability-Tiered Rendering:**
  - **Tier 0 (WebGL2 Compatibility):** Clean PBR, PCF shadows, IBL, AgX/ACES tone mapping, FXAA everywhere.
  - **Tier 1 (WebGPU Modern):** Render Graph, Clustered Forward+, GPU culling & indirect/bundled draws, GTAO, SSR, Physical Sky, Bloom, and 100k+ GPU Compute Particles.
  - **Tier 2 (Native Desktop):** Vulkan / Metal / DX12 with multi-threaded command encoding and native throughput.
- **Lean Dual-WASM Delivery:** `@3holo/web` dynamically loads either the slim `webgpu` WASM binary or the `webgl2` fallback binary so modern browsers never pay the bundle cost of WebGL2 translation.

## Workspace Architecture (V2)

| Crate / Package | Status | Responsibility |
|---|---|---|
| `crates/holo3-core` | Milestone 1 (Active) | SIMD math (`glam`), `Transform`, `Ray`, `Aabb`, `BoundingSphere`, `Frustum`, SAH-BVH, Generational `Arena`/`Handle`, `ResourcePool`, `FixedTimestep`, `EventQueue`, physical units (`Lux`, `Lumens`, `Kelvin`, `Ev100`), `HoloError`. |
| `crates/holo3-world` | Milestone 1 (Active) | CPU-only SoA Scene Graph, hierarchy propagation, layers/tags, frustum culling, World BVH raycasting, Physical Camera & Lights, Physical PBR Material IR & Instances, Mesh CPU data, Environment/PostFX settings, `.3holo` JSON scene serialization. |
| `crates/holo3-render` | Milestone 2 (Planned) | `wgpu` Render Graph (RDG), Capability Tiers 0/1/2, Shader Composer, PBR, CSM/PCF shadows, IBL, PostFX, Headless PNG rendering. |
| `crates/holo3-assets` | Milestone 2/4 (Planned) | Procedural geometry, glTF 2.0 / GLB, KTX2, HDR/EXR, async streaming & hot-reload. |
| `crates/holo3-gameplay` | Milestone 3–6 (Planned) | Feature-gated Animation/Skinning, Input, Physics (`rapier3d` optional), 3D Spatial Audio. |
| `crates/holo3` | Milestone 2 (Planned) | Unified ergonomic Rust public facade crate. |
| `crates/holo3-wasm` & `packages/3holo-web` | Milestone 3 (Planned) | Zero-copy batched command buffer WASM bridge, Dual-WASM loader, `@3holo/web` TypeScript SDK, and optional 3Holo Studio overlay. |

See [docs/architecture.md](docs/architecture.md) for the full architectural blueprint.

## Development & Verification

```bash
# Formatting check
cargo fmt --all -- --check

# Strict Clippy lints (zero unwrap/expect/panic in library crates)
cargo clippy --workspace --all-targets --all-features -- -D warnings

# Native unit & integration tests
cargo test --workspace --all-features

# WebAssembly target verification
cargo check --workspace --target wasm32-unknown-unknown
```

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
