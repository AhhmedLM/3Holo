# 3Holo Architecture (V2)

This document defines the architectural foundations of **3Holo** (`holo3` Rust workspace + `@3holo/web` TypeScript SDK).

## 1. Design Principles

1. **Layered, Acyclic Dependency Graph:**
   CPU simulation, scene representation, and asset intermediate representations (`holo3-core`, `holo3-world`) have **zero GPU dependencies**. They compile in seconds, execute headlessly on any platform, and feed the renderer in a clean unidirectional data flow (`World -> Extract -> Render Graph -> GPU`).
2. **Data-Oriented Storage (SoA) with Ergonomic Handles:**
   Internally, `holo3-world` stores transforms, bounds, visibility, hierarchy links, and metadata in Structure-of-Arrays (SoA) tables indexed by ABA-safe generational `Handle<T>`. Externally, developers interact with a clean, Three.js-simple API without fighting raw indices or `Rc<RefCell<_>>` graphs.
3. **Physical Units Everywhere (UE5-Grade Consistency):**
   - Directional lights use **Lux** (`lx`).
   - Point and Spot lights use luminous power in **Lumens** (`lm`).
   - Color temperature uses **Kelvin** (`K`) converted to linear sRGB via a physically based Planckian approximation.
   - Cameras use physical exposure (**f-stop**, **shutter speed**, **ISO** -> **EV100**) with support for reverse-Z depth precision.
4. **Capability-Tiered Rendering (Never Trapped by WebGL2):**
   Instead of crippling the renderer to WebGL2's lowest common denominator, `holo3-render` is architected around explicit scalability tiers:
   - **Tier 0 (WebGL2 Compatibility):** Standard PBR, PCF shadows, IBL, AgX/ACES tone mapping, FXAA, CPU culling + instancing.
   - **Tier 1 (WebGPU Modern):** Render Dependency Graph (RDG), Clustered Forward+ lighting, GPU frustum culling & indirect/bundled draws, GTAO, SSR, Physical Sky, Dual-Kawase Bloom, and 100k+ Compute Particles.
   - **Tier 2 (Native Vulkan / Metal / DX12):** Multi-threaded encoding, bindless descriptor paths, and high-resolution desktop presets.
5. **Material IR, Material Instances, and Shader Composer:**
   Materials are represented as structured data (`PbrSurface`, `MaterialInstance`, and composable `MaterialGraph` nodes) in `holo3-world`, then lowered into backend-compatible WGSL by `holo3-render`. Parameter overrides on `MaterialInstance` never trigger shader recompilation.
6. **Dual-WASM Dynamic Delivery:**
   `@3holo/web` ships separate optimized `webgpu` and `webgl2` WASM bundles and dynamically streams only the bundle matching the user's browser (`navigator.gpu`), avoiding shipping WebGL2 translation layers to WebGPU browsers.
7. **Optional Live Studio Overlay (`3Holo Studio`):**
   An opt-in dev overlay provides a UE5-inspired Outliner, Viewport Gizmos, Live Material/Lighting/PostFX Details panel, Debug Buffer Views, and Frame Profiler, while stripping completely out of production builds via feature flags.

## 2. Workspace Layout

```text
3Holo/
├── Cargo.toml                  # Workspace manifest & strict lint policy
├── crates/
│   ├── holo3-core/             # Math, BVH, Generational Arena, Pools, Time, Events, Physical Units
│   ├── holo3-world/            # SoA Scene Graph, Cameras, Lights, Material IR, MeshData, .3holo I/O
│   ├── holo3-render/           # (Milestone 2) wgpu Render Graph, PBR, Shadows, PostFX, Headless PNG
│   ├── holo3-assets/           # (Milestone 2/4) Primitives, glTF/GLB, KTX2, HDR, Streaming
│   ├── holo3-gameplay/         # (Milestone 3-6) Animation, Input, Physics, 3D Audio (feature-gated)
│   ├── holo3/                  # (Milestone 2) Unified ergonomic facade crate
│   └── holo3-wasm/             # (Milestone 3) Batched command-buffer WASM bridge
├── packages/
│   └── 3holo-web/              # (Milestone 3) @3holo/web TypeScript SDK + Studio overlay
├── examples/                   # Native & Web runnable demos
└── docs/                       # Architecture, API guides, benchmarks, migration guide
```

## 3. Quality Guardrails

- **Zero panics in library code:** `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::todo`, and `clippy::unimplemented` are denied at the workspace level.
- **Cross-target verification:** Every milestone verifies native builds/tests and `wasm32-unknown-unknown` compilation in CI.
- **Visual regression testing:** Starting in Milestone 2, headless offscreen PNG renders verify PBR shading, shadows, transforms, and post-processing automatically.
