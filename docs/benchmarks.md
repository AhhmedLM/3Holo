# 3Holo Engine Benchmarks & Bundle Metrics

All figures below were measured directly from this repository using `cargo run -p holo3 --example bench_suite`, `./scripts/build-wasm.sh`, and `npm run build`.

---

## 1. Dual-WASM Bundle Size Comparison (`release-wasm` + `wasm-opt -Oz`)

3Holo's **Dual-WASM Dynamic Loader** (`@3holo/web`) splits the WebGPU and WebGL2 backends into separate WASM binaries so modern WebGPU browsers never download `wgpu-core`, `wgpu-hal`, or the `naga` GLSL translator. With `lto = "fat"`, `strip = "debuginfo"`, `wasm-bindgen --remove-name-section --remove-producers-section`, and `wasm-opt v123 -Oz`:

| Artifact | Raw `.wasm` Size | Gzipped Size (`gzip -9`) | JS Bindings | Contents |
|---|---:|---:|---:|---|
| **`holo3-webgpu` WASM** (`--features webgpu`) | **1,066 KB** | **430 KB** | 89 KB | Full PBR, 255-Light Tiled Forward+, Shadows, Sky, Bloom/AgX/FXAA + IGN Dithering, GPU Compute Particles, glTF 2.0/GLB Template Cache, Skinning, BVH, Physics/CharacterController, 3D Web Audio |
| **`holo3-webgl2` WASM** (`--features webgl`) | **2,484 KB** | **978 KB** | 96 KB | Same engine + full `wgpu-core` / `wgpu-hal` / `naga` GLSL fallback for legacy browsers |
| **`@3holo/web` + Playground + 3Holo Studio JS** | 25.3 KB | **8.83 KB** | — | TypeScript SDK, Batched CommandBuffer, `InstancedBatch`, OrbitControls, Crystal 3D Game & Studio UI |
| **Dual-WASM Bandwidth Savings (WebGPU vs WebGL2)** | **-1,418 KB (-57.1%)** | **-548 KB (-56.0%)** | **-7 KB** | Streamed selectively via `navigator.gpu` capability probe |

---

## 2. Automatic GPU Instancing, Tiled Forward+ Lighting & Draw-Call Compression

Measured via `cargo run --release -p holo3 --example bench_suite` and `pbr_showcase`:

| Test Scene | Visible Objects / Lights | Material Variants | PBR Instanced Batches | Total Draw Calls (incl. Shadow, Sky, Bloom, PostFX) |
|---|---:|---:|---:|---:|
| **1,000 Unique Colored Cubes** | 1,000 objects | 1,000 `MaterialInstance`s | **1 batch** | **5 draw calls** (99.9% reduction!) |
| **64 Simultaneous Dynamic Lights** | 64 point lights (up to **255** supported) | Tiled Forward+ (`16×16` 256-bit tile grid) | **1 batch** | **4 draw calls** (WebGPU + WebGL2 compatible) |
| **PBR Material Showcase** | 14 objects | 10 sphere `MaterialInstance`s + 4 hero meshes | **5 batches** | **13 draw calls** |
| **100,000 GPU Compute Particles** | 100,000 particles + 2 meshes | Compute simulated + HDR Bloom | **1 particle draw** | **8 draw calls** |

---

## 3. SoA Scene Graph, Dynamic Transforms & SAH-BVH Spatial Throughput

Measured via `cargo run --release -p holo3 --example bench_suite` on x86_64 Linux:

| Benchmark | Result (`--release`) | Notes |
|---|---:|---|
| 10,000-node SoA spawn | **6.02 ms** | Generational handle allocation across parallel SoA arrays |
| 10,000-node transform propagation | **0.59 ms** | Inline flat-root fast path; clean frames return in **O(1)** (`0` updates) |
| 10,000-node SAH-BVH build | **7.90 ms** | 8-bin Surface Area Heuristic flat BVH (built lazily for static scenes & raycasts) |
| BVH Frustum Culling (10k static nodes) | **436.6 µs / frame** (8,064 visible) | Hierarchical BVH frustum test |
| BVH Raycast across 10,000 nodes | **0.59 µs / ray** | Iterative stack traversal (zero heap allocations per ray) |
| **15,000 Dynamic Scene Nodes** (`set_transforms_bulk` + prop + cull) | **1.31 ms / frame** (12,235 visible) | Zero per-frame BVH rebuilds; linear SoA frustum scan while moving |
| **15,000 `DynamicInstancedBatch`** (flat TRS → GPU matrices) | **0.30 ms / frame** | Bypasses scene graph & BVH entirely for massive animated instanced meshes |

---

## Reproducing Benchmarks

```bash
# Run Rust SoA, BVH, Dynamic Instancing, and 64-Light Tiled Forward+ benchmark suite
cargo run --release -p holo3 --example bench_suite

# Build & measure Dual-WASM bundle sizes
./scripts/build-wasm.sh
```
