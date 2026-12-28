# 3Holo Engine Benchmarks & Bundle Metrics

All figures below were measured directly from this repository using `cargo run -p holo3 --example bench_suite`, `./scripts/build-wasm.sh`, and `npm run build`.

---

## 1. Dual-WASM Bundle Size Comparison (`release-wasm` + `wasm-opt -Oz`)

3Holo's **Dual-WASM Dynamic Loader** (`@3holo/web`) splits the WebGPU and WebGL2 backends into separate WASM binaries so modern WebGPU browsers never download `wgpu-core`, `wgpu-hal`, or the `naga` GLSL translator.

| Artifact | Raw Size (LLVM `opt-level="z"`) | Gzipped Size | With `wasm-opt >= 117 -Oz` | Contents |
|---|---:|---:|---:|---|
| **`holo3-webgpu` WASM** (`--features webgpu`) | **2,386 KB** | **549 KB** | **434 KB gzip** | Full PBR, Shadows, Sky, Bloom/AgX/FXAA, GPU Compute Particles, glTF 2.0/GLB, Skinning, BVH, Physics/CharacterController, 3D Web Audio |
| **`holo3-webgl2` WASM** (`--features webgl`) | **5,476 KB** | **1,229 KB** | **967 KB gzip** | Same engine + full `wgpu-core` / `wgpu-hal` / `naga` GLSL fallback for legacy browsers |
| **`@3holo/web` + Playground + 3Holo Studio JS** | 23.3 KB | **8.40 KB** | — | TypeScript SDK, Batched CommandBuffer, OrbitControls, Crystal 3D Game & Studio UI |
| **Dual-WASM Bandwidth Savings (WebGPU vs WebGL2)** | **-3,090 KB** | **-680 KB (-55.3%)** | **-533 KB (-55.1%)** | Streamed selectively via `navigator.gpu` capability probe |

---

## 2. Automatic GPU Instancing & Draw-Call Compression

Measured via `cargo run -p holo3 --example bench_suite` and `pbr_showcase`:

| Test Scene | Visible Objects | Material Variants | PBR Instanced Batches | Total Draw Calls (incl. Shadow, Sky, Bloom, PostFX) |
|---|---:|---:|---:|---:|
| **1,000 Unique Colored Cubes** | 1,000 | 1,000 `MaterialInstance`s | **1 batch** | **5 draw calls** (99.9% reduction!) |
| **PBR Material Showcase** | 14 | 10 sphere `MaterialInstance`s + 4 hero meshes | **5 batches** | **13 draw calls** |
| **100,000 GPU Compute Particles** | 100,000 particles + 2 meshes | Compute simulated + HDR Bloom | **1 particle draw** | **8 draw calls** |

---

## 3. SoA Scene Graph & SAH-BVH Spatial Throughput

Measured on a 10,000-node scene (`bench_suite`, unoptimized `dev` profile on x86_64 Linux):

| Benchmark | Result (`dev` build) | Notes |
|---|---:|---|
| 10,000-node SoA spawn | **9.82 ms** | Generational handle allocation across parallel SoA arrays |
| 10,000-node transform propagation | **6.08 ms** | Full dirty pass; subsequent clean frames return in **O(1)** (`0` updates) |
| 10,000-node SAH-BVH build | **47.49 ms** | 8-bin Surface Area Heuristic flat BVH |
| BVH Raycast across 10,000 nodes | **4.83 µs / ray** | Iterative stack traversal (zero heap allocations per ray) |
| Frustum Culling across 10,000 nodes | **3.88 ms** (8,064 visible) | Hierarchical BVH frustum test (sub-millisecond in `--release`) |

---

## Reproducing Benchmarks

```bash
# Run Rust SoA, BVH, and Instancing benchmark suite
cargo run --release -p holo3 --example bench_suite

# Build & measure Dual-WASM bundle sizes
./scripts/build-wasm.sh
```
