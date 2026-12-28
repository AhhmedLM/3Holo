# Migrating from Three.js to 3Holo (`@3holo/web`)

3Holo is designed so Three.js developers feel immediately at home while gaining predictable Rust/WASM frame times, automatic GPU instancing, zero `.dispose()` leaks, UE5-grade physical lighting, and Native Desktop portability.

---

## Side-by-Side Concept Mapping

| Three.js (r171+ / WebGPU) | 3Holo (`@3holo/web`) | Key Advantage in 3Holo |
|---|---|---|
| `new THREE.WebGPURenderer({ canvas })` | `await HoloEngine.create(canvas, loader)` | Dual-WASM dynamic loader streams slim `webgpu` OR `webgl2` fallback automatically. |
| `new THREE.Scene()` + `scene.add(mesh)` | `engine.spawnSphere(...)` / `engine.spawnBox(...)` | Flat SoA scene graph inside Rust/WASM — zero per-frame JS GC allocations. |
| `new THREE.MeshPhysicalMaterial(...)` | `engine.createMaterial(...)` + `engine.createMaterialInstance(...)` | `MaterialInstance` overrides never trigger shader recompilation and auto-instance! |
| `InstancedMesh` / `BatchedMesh` (manual setup) | Automatic GPU Instancing | Simply reuse a mesh + master material; 3Holo merges instances into 1 draw call automatically. |
| `mesh.geometry.dispose()` / `material.dispose()` | `node.destroy()` | Generational `Handle<T>` + `ResourcePool` automatically evict freed GPU buffers — zero leaks. |
| `THREE.Raycaster` (CPU JS loop) | `engine.raycastScreen(ndcX, ndcY)` | Native Rust SAH-binned BVH traversal in microseconds. |
| `OrbitControls` from `three/addons` | `new OrbitControls(canvas)` | Built-in, zero extra addon imports, flushes via batched command buffer. |
| `GLTFLoader` + `AnimationMixer` | `engine.loadGlb(name, bytes, pos)` | Native Rust glTF 2.0/GLB parser + skeleton & animation mixer. |
| External Stats.js + lil-gui + Spector | `attachStudio(engine)` (`F1`) | Integrated UE5-style live Profiler, Debug Buffers (`Normals/Roughness/Metallic/Depth`), Outliner, Sun/PostFX sliders & `.3holo` export. |

---

## Code Comparison: Lit PBR Scene

### Before (Three.js)
```ts
const renderer = new THREE.WebGPURenderer({ canvas, antialias: true });
await renderer.init();
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 200);
camera.position.set(0, 3, 8);

const sun = new THREE.DirectionalLight(0xffffff, 3.0);
sun.position.set(8, 12, 8);
sun.castShadow = true;
scene.add(sun);

const geo = new THREE.SphereGeometry(0.5, 36, 24);
const mat = new THREE.MeshStandardMaterial({ color: 0xffc855, metalness: 0.95, roughness: 0.18 });
const mesh = new THREE.Mesh(geo, mat);
mesh.castShadow = true;
scene.add(mesh);

// Remember to manually call geo.dispose(), mat.dispose(), renderer.dispose() on teardown!
```

### After (3Holo `@3holo/web`)
```ts
const engine = await HoloEngine.create(canvas, {
  loadWebGpu: () => import("/wasm/webgpu/holo3_wasm.js"),
  loadWebGl2: () => import("/wasm/webgl2/holo3_wasm.js"),
});

engine.setSkyAtmosphere(30, 42);
engine.addSun("KeySun", 5200, [8, 12, 8]); // Physical Lux + auto-fitted PCF shadow frustum!

const gold = engine.createMaterial({
  name: "Gold",
  color: [1.0, 0.78, 0.34, 1.0],
  metallic: 0.95,
  roughness: 0.18,
});
const sphere = engine.spawnSphere("GoldSphere", gold, [0, 1, 0]);

const orbit = new OrbitControls(canvas);
engine.startLoop(() => orbit.apply(engine));
```

## Migration Tips

1. **Physical Units:** Convert arbitrary Three.js light intensities (`1.0–5.0`) into physical Lux (e.g., `5000` lx for a studio sun) or Lumens (`1000–30000` lm for point lights).
2. **Batching:** Avoid calling raw `wasm` methods in tight JS loops — always mutate via `SceneNode` methods (`setPosition`, `setRotationEuler`, `setScale`), which automatically batch into `engine.commands`.
3. **Production Stripping:** Only import `@3holo/web/studio` in development or behind a dev flag so your production bundle excludes the Studio UI completely.
