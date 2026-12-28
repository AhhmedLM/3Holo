import { CommandBuffer } from "./command-buffer.js";
import { loadHoloWasm, type DualWasmLoaderOptions } from "./loader.js";
import {
  DebugView,
  PrimitiveKind,
  ToneMapping,
  type BackendKind,
  type ColorRGBA,
  type DebugViewMode,
  type FrameStats,
  type HoloWasmAppHandle,
  type MaterialInstanceOptions,
  type OutlinerNode,
  type PbrMaterialOptions,
  type PostProcessConfig,
  type PrimitiveKindId,
  type Quat,
  type Vec3,
} from "./types.js";

/** Converts XYZ Euler angles (radians) into a unit quaternion `[x, y, z, w]`. */
export function eulerToQuat(rx: number, ry: number, rz: number): Quat {
  const cx = Math.cos(rx * 0.5);
  const sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5);
  const sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5);
  const sz = Math.sin(rz * 0.5);
  return [
    sx * cy * cz + cx * sy * sz,
    cx * sy * cz - sx * cy * sz,
    cx * cy * sz + sx * sy * cz,
    cx * cy * cz - sx * sy * sz,
  ];
}

/** Handle wrapper representing a Master PBR Material or MaterialInstance. */
export class PBRMaterial {
  readonly handle: bigint;
  readonly isInstance: boolean;
  readonly name: string;

  constructor(handle: bigint, isInstance: boolean, name: string) {
    this.handle = handle;
    this.isInstance = isInstance;
    this.name = name;
  }
}

/**
 * Ergonomic scene node handle (Three.js-like mutators backed by 3Holo's batched CommandBuffer).
 */
export class SceneNode {
  readonly handle: bigint;
  readonly name: string;
  private pos: [number, number, number];
  private rot: [number, number, number, number] = [0, 0, 0, 1];
  private scl: [number, number, number];
  private visible = true;
  private readonly engine: HoloEngine;

  constructor(
    engine: HoloEngine,
    handle: bigint,
    name: string,
    pos: Vec3,
    scale: Vec3,
  ) {
    this.engine = engine;
    this.handle = handle;
    this.name = name;
    this.pos = [pos[0], pos[1], pos[2]];
    this.scl = [scale[0], scale[1], scale[2]];
  }

  get position(): Vec3 {
    return this.pos;
  }

  setPosition(x: number, y: number, z: number): this {
    this.pos[0] = x;
    this.pos[1] = y;
    this.pos[2] = z;
    this.pushTransform();
    return this;
  }

  setRotationEuler(rx: number, ry: number, rz: number): this {
    const q = eulerToQuat(rx, ry, rz);
    this.rot[0] = q[0];
    this.rot[1] = q[1];
    this.rot[2] = q[2];
    this.rot[3] = q[3];
    this.pushTransform();
    return this;
  }

  setScale(sx: number, sy = sx, sz = sx): this {
    this.scl[0] = sx;
    this.scl[1] = sy;
    this.scl[2] = sz;
    this.pushTransform();
    return this;
  }

  setVisible(visible: boolean): this {
    this.visible = visible;
    this.engine.commands.setVisible(this.handle, visible);
    return this;
  }

  isVisible(): boolean {
    return this.visible;
  }

  destroy(): void {
    this.engine.despawnNode(this.handle);
  }

  private pushTransform(): void {
    this.engine.commands.setTransform(this.handle, this.pos, this.rot, this.scl);
  }
}

/**
 * High-throughput dynamic GPU instancing batch (Three.js `InstancedMesh`-like fast path)
 * that streams flat typed arrays (`Float32Array`) directly into `holo3-render` with zero
 * scene-graph or BVH overhead.
 */
export class InstancedBatch {
  readonly handle: bigint;
  readonly name: string;
  private visible = true;
  private readonly wasm: HoloWasmAppHandle;

  constructor(wasm: HoloWasmAppHandle, handle: bigint, name: string) {
    this.wasm = wasm;
    this.handle = handle;
    this.name = name;
  }

  /** Bulk-updates column-major 4x4 world matrices (`16` floats per instance). */
  setMatrices(matrices: Float32Array): number {
    return this.wasm.update_instanced_matrices(this.handle, matrices);
  }

  /** Bulk-updates packed TRS transforms (`10` floats per instance: `pos3, quat4, scale3`). */
  setTransforms(trs: Float32Array): number {
    return this.wasm.update_instanced_trs(this.handle, trs);
  }

  /** Bulk-updates compact `[px, py, pz, sx, sy, sz]` tuples (`6` floats per instance). */
  setPositionsScales(posScales: Float32Array): number {
    return this.wasm.update_instanced_positions_scales(this.handle, posScales);
  }

  /** Bulk-updates per-instance linear RGBA colors (`4` floats per instance). */
  setColors(colors: Float32Array): number {
    return this.wasm.update_instanced_colors(this.handle, colors);
  }

  /** Toggles batch visibility. */
  setVisible(visible: boolean): this {
    this.visible = visible;
    this.wasm.set_instanced_batch_visible(this.handle, visible);
    return this;
  }

  isVisible(): boolean {
    return this.visible;
  }

  /** Removes this instanced batch from the world and frees its CPU/GPU instance data. */
  destroy(): boolean {
    return this.wasm.remove_instanced_batch(this.handle);
  }
}

/** Three.js-style damped spherical orbit controller for `<canvas>` interaction. */
export class OrbitControls {
  target: [number, number, number] = [0, 0.9, 0];
  distance = 8.2;
  yaw = 0.25;
  pitch = 0.34;
  fovDegrees = 48;
  enabled = true;

  private dragging = false;
  private lastX = 0;
  private lastY = 0;
  private readonly canvas: HTMLCanvasElement;
  private readonly cleanup: () => void;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;

    const onDown = (e: PointerEvent) => {
      if (!this.enabled || e.button !== 0) return;
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (!this.dragging || !this.enabled) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.yaw -= dx * 0.0065;
      this.pitch = Math.max(-1.35, Math.min(1.42, this.pitch + dy * 0.0065));
    };
    const onUp = (e: PointerEvent) => {
      if (!this.dragging) return;
      this.dragging = false;
      if (canvas.hasPointerCapture(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId);
      }
    };
    const onWheel = (e: WheelEvent) => {
      if (!this.enabled) return;
      e.preventDefault();
      this.distance = Math.max(2.2, Math.min(40, this.distance * (1 + e.deltaY * 0.001)));
    };

    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    this.cleanup = () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("wheel", onWheel);
    };
  }

  /** Pushes the computed camera look-at transform into the engine's batched command buffer. */
  apply(engine: HoloEngine): Vec3 {
    const cosP = Math.cos(this.pitch);
    const eye: Vec3 = [
      this.target[0] + this.distance * cosP * Math.sin(this.yaw),
      this.target[1] + this.distance * Math.sin(this.pitch),
      this.target[2] + this.distance * cosP * Math.cos(this.yaw),
    ];
    engine.setCameraLookAt(eye, this.target, this.fovDegrees);
    return eye;
  }

  dispose(): void {
    this.cleanup();
    void this.canvas;
  }
}

/**
 * Primary TypeScript entry point for **3Holo** web games (`@3holo/web`).
 *
 * Designed for Three.js-level simplicity (~15 lines to boot a physically lit PBR scene)
 * backed by Rust/WASM, zero-GC batched command buffers, and UE5-grade control.
 */
export class HoloEngine {
  readonly canvas: HTMLCanvasElement;
  readonly backend: BackendKind;
  readonly commands = new CommandBuffer();

  private readonly wasm: HoloWasmAppHandle;
  private rafId: number | null = null;
  private lastTimeMs = 0;
  private smoothedFps = 60;
  private postProcessState: PostProcessConfig = {
    toneMapping: ToneMapping.AgX,
    bloomEnabled: true,
    fxaaEnabled: true,
    exposureCompensation: 0.0,
    bloomIntensity: 0.22,
    bloomThreshold: 1.05,
    saturation: 1.0,
    contrast: 1.0,
  };
  private debugViewState: DebugViewMode = DebugView.Lit;
  private sunNodeHandle: bigint | null = null;

  private constructor(canvas: HTMLCanvasElement, backend: BackendKind, wasm: HoloWasmAppHandle) {
    this.canvas = canvas;
    this.backend = backend;
    this.wasm = wasm;
  }

  /** Creates and initializes a 3Holo engine bound to `canvas` via the Dual-WASM loader. */
  static async create(
    canvas: HTMLCanvasElement,
    loaderOptions: DualWasmLoaderOptions,
  ): Promise<HoloEngine> {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor((canvas.clientWidth || 960) * dpr));
    const height = Math.max(1, Math.floor((canvas.clientHeight || 540) * dpr));
    canvas.width = width;
    canvas.height = height;

    const loaded = await loadHoloWasm(loaderOptions);
    const app = await loaded.module.HoloWasmApp.create(canvas, width, height);
    return new HoloEngine(canvas, loaded.backend, app);
  }

  /** Resizes the backing WebGPU/WebGL2 swapchain to match CSS layout size and DPR. */
  resizeToDisplaySize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.wasm.resize(width, height);
    }
  }

  createStudioGridMaterial(name = "StudioGrid", size = 512, cells = 8, roughness = 0.44): PBRMaterial {
    const handle = this.wasm.add_studio_grid_material(name, size, cells, roughness);
    return new PBRMaterial(handle, false, name);
  }

  createMaterial(options: PbrMaterialOptions = {}): PBRMaterial {
    const name = options.name ?? "PBRMaterial";
    const c = options.color ?? [1, 1, 1, 1];
    const em = options.emissive ?? [0, 0, 0];
    const handle = this.wasm.add_pbr_material(
      name,
      c[0],
      c[1],
      c[2],
      c[3],
      options.metallic ?? 0.0,
      options.roughness ?? 0.45,
      options.clearcoat ?? 0.0,
      em[0],
      em[1],
      em[2],
      options.emissiveStrength ?? 1.0,
    );
    return new PBRMaterial(handle, false, name);
  }

  createMaterialInstance(parent: PBRMaterial, options: MaterialInstanceOptions = {}): PBRMaterial {
    const name = options.name ?? `${parent.name}_Inst`;
    const c = options.color ?? [1, 1, 1, 1];
    const handle = this.wasm.add_material_instance(
      name,
      parent.handle,
      c[0],
      c[1],
      c[2],
      c[3],
      options.metallic ?? 0.0,
      options.roughness ?? 0.45,
      options.clearcoat ?? 0.0,
    );
    return new PBRMaterial(handle, true, name);
  }

  spawnPrimitive(
    kind: PrimitiveKindId,
    name: string,
    material: PBRMaterial,
    position: Vec3 = [0, 0, 0],
    scale: Vec3 = [1, 1, 1],
  ): SceneNode {
    const handle = this.wasm.spawn_primitive(
      kind,
      name,
      material.handle,
      material.isInstance,
      position[0],
      position[1],
      position[2],
      scale[0],
      scale[1],
      scale[2],
    );
    return new SceneNode(this, handle, name, position, scale);
  }

  spawnBox(name: string, material: PBRMaterial, pos: Vec3 = [0, 0, 0], scale: Vec3 = [1, 1, 1]): SceneNode {
    return this.spawnPrimitive(PrimitiveKind.Box, name, material, pos, scale);
  }

  spawnSphere(name: string, material: PBRMaterial, pos: Vec3 = [0, 0, 0], scale: Vec3 = [1, 1, 1]): SceneNode {
    return this.spawnPrimitive(PrimitiveKind.Sphere, name, material, pos, scale);
  }

  spawnPlane(name: string, material: PBRMaterial, pos: Vec3 = [0, 0, 0], scale: Vec3 = [20, 1, 20]): SceneNode {
    return this.spawnPrimitive(PrimitiveKind.Plane, name, material, pos, scale);
  }

  spawnTorus(name: string, material: PBRMaterial, pos: Vec3 = [0, 0, 0], scale: Vec3 = [1, 1, 1]): SceneNode {
    return this.spawnPrimitive(PrimitiveKind.Torus, name, material, pos, scale);
  }

  spawnCylinder(name: string, material: PBRMaterial, pos: Vec3 = [0, 0, 0], scale: Vec3 = [1, 1, 1]): SceneNode {
    return this.spawnPrimitive(PrimitiveKind.Cylinder, name, material, pos, scale);
  }

  despawnNode(handle: bigint): number {
    return this.wasm.despawn_node(handle);
  }

  addSun(name: string, lux: number, pos: Vec3): bigint {
    const handle = this.wasm.add_sun(name, lux, pos[0], pos[1], pos[2]);
    this.sunNodeHandle = handle;
    return handle;
  }

  addPointLight(name: string, lumens: number, range: number, color: Vec3, pos: Vec3): bigint {
    return this.wasm.add_point_light(
      name,
      lumens,
      range,
      color[0],
      color[1],
      color[2],
      pos[0],
      pos[1],
      pos[2],
    );
  }

  setSkyAtmosphere(sunElevationDeg: number, sunAzimuthDeg: number, ambientIntensity = 0.52): void {
    this.wasm.set_sky_atmosphere(sunElevationDeg, sunAzimuthDeg, ambientIntensity);
  }

  enableParticles(count: number, origin: Vec3 = [0, 0.3, 0]): void {
    this.wasm.enable_particles(count, origin[0], origin[1], origin[2]);
  }

  disableParticles(): void {
    this.wasm.disable_particles();
  }

  /** Registers a `.glb` asset once in the WASM template cache and returns its `templateId`. */
  registerGlbTemplate(bytes: Uint8Array): number {
    return this.wasm.register_glb_template(bytes);
  }

  /** Spawns a GPU-instanced copy of a cached GLB template with explicit position/rotation/scale. */
  instantiateGlb(
    templateId: number,
    name: string,
    pos: Vec3 = [0, 0, 0],
    rot: Quat = [0, 0, 0, 1],
    scale: Vec3 = [1, 1, 1],
  ): SceneNode {
    const handle = this.wasm.instantiate_glb(
      templateId,
      name,
      pos[0],
      pos[1],
      pos[2],
      rot[0],
      rot[1],
      rot[2],
      rot[3],
      scale[0],
      scale[1],
      scale[2],
    );
    return new SceneNode(this, handle, name, pos, scale);
  }

  loadGlb(name: string, bytes: Uint8Array = new Uint8Array(0), pos: Vec3 = [0, 0, 0]): bigint {
    return this.wasm.load_glb(name, bytes, pos[0], pos[1], pos[2]);
  }

  /** Deep-clones an existing node or GLB hierarchy, sharing GPU meshes for Automatic GPU Instancing. */
  cloneNode(
    source: SceneNode | bigint,
    name: string,
    pos: Vec3 = [0, 0, 0],
    rot: Quat = [0, 0, 0, 1],
    scale: Vec3 = [1, 1, 1],
  ): SceneNode {
    const srcHandle = typeof source === "bigint" ? source : source.handle;
    const handle = this.wasm.clone_node(
      srcHandle,
      name,
      pos[0],
      pos[1],
      pos[2],
      rot[0],
      rot[1],
      rot[2],
      rot[3],
      scale[0],
      scale[1],
      scale[2],
    );
    return new SceneNode(this, handle, name, pos, scale);
  }

  /** Creates a fast bulk-updatable `InstancedBatch` bypassing per-node scene-graph & BVH overhead. */
  createInstancedBatch(
    kind: PrimitiveKindId,
    name: string,
    material: PBRMaterial,
    count: number,
    castShadows = true,
  ): InstancedBatch {
    const handle = this.wasm.create_instanced_batch(
      kind,
      name,
      material.handle,
      material.isInstance,
      count,
      castShadows,
    );
    return new InstancedBatch(this.wasm, handle, name);
  }

  /** Creates a custom-tessellation sphere `InstancedBatch` (`segments x rings`). */
  createSphereInstancedBatch(
    name: string,
    segments: number,
    rings: number,
    material: PBRMaterial,
    count: number,
    castShadows = true,
  ): InstancedBatch {
    const handle = this.wasm.create_instanced_batch_sphere(
      name,
      segments,
      rings,
      material.handle,
      material.isInstance,
      count,
      castShadows,
    );
    return new InstancedBatch(this.wasm, handle, name);
  }

  setCameraLookAt(eye: Vec3, target: Vec3, fovDegrees = 48): void {
    this.commands.setCameraLookAt(eye, target, fovDegrees);
  }

  setPostProcess(partial: Partial<PostProcessConfig>): void {
    this.postProcessState = { ...this.postProcessState, ...partial };
    this.commands.setPostProcess(this.postProcessState);
  }

  getPostProcess(): PostProcessConfig {
    return { ...this.postProcessState };
  }

  setDebugView(mode: DebugViewMode): void {
    this.debugViewState = mode;
    this.commands.setDebugView(mode);
  }

  getDebugView(): DebugViewMode {
    return this.debugViewState;
  }

  updateSun(pos: Vec3, lux: number, kelvin: number): void {
    if (this.sunNodeHandle !== null) {
      this.commands.setSun(this.sunNodeHandle, pos, lux, kelvin);
    }
  }

  setExposure(ev100: number): void {
    this.commands.setExposure(ev100);
  }

  updateMaterial(
    handle: bigint,
    color: ColorRGBA,
    metallic: number,
    roughness: number,
    clearcoat = 0,
    emissiveStrength = 1,
  ): void {
    this.commands.setMaterial(handle, color, metallic, roughness, clearcoat, emissiveStrength);
  }

  raycastScreen(ndcX: number, ndcY: number): bigint {
    this.commands.flush(this.wasm);
    return this.wasm.raycast_screen(ndcX, ndcY);
  }

  // Built-in Rust Physics + Character Controller + 3D Spatial Audio
  addPhysicsBox(tag: number, center: Vec3, halfExtents: Vec3): void {
    this.wasm.add_physics_box(
      tag,
      center[0],
      center[1],
      center[2],
      halfExtents[0],
      halfExtents[1],
      halfExtents[2],
    );
  }

  addTriggerSphere(tag: number, center: Vec3, radius: number): void {
    this.wasm.add_trigger_sphere(tag, center[0], center[1], center[2], radius);
  }

  setCharacterPosition(pos: Vec3): void {
    this.wasm.set_character_position(pos[0], pos[1], pos[2]);
  }

  stepCharacter(velX: number, velZ: number, jump: boolean, dt: number): {
    position: [number, number, number];
    grounded: boolean;
  } {
    const out = this.wasm.step_character(velX, velZ, jump, dt);
    return {
      position: [out[0] ?? 0, out[1] ?? 0, out[2] ?? 0],
      grounded: (out[3] ?? 0) > 0.5,
    };
  }

  queryTriggers(pos: Vec3, radius: number): Uint32Array {
    return this.wasm.query_triggers(pos[0], pos[1], pos[2], radius);
  }

  playSpatialChime(pos: Vec3, freqHz: number, durationS = 0.25): void {
    this.wasm.play_spatial_chime(pos[0], pos[1], pos[2], freqHz, durationS);
  }

  /** Flushes queued batched commands and renders one frame. */
  renderFrame(dt: number): void {
    this.resizeToDisplaySize();
    this.commands.flush(this.wasm);
    this.wasm.render_frame(dt);
  }

  /** Starts a smooth `requestAnimationFrame` loop. */
  startLoop(onTick?: (dt: number, elapsed: number) => void): void {
    this.stopLoop();
    const startMs = performance.now();
    this.lastTimeMs = startMs;

    const frame = (nowMs: number) => {
      const dt = Math.min(Math.max((nowMs - this.lastTimeMs) / 1000, 0.0001), 0.05);
      this.lastTimeMs = nowMs;
      this.smoothedFps = this.smoothedFps * 0.9 + (1 / dt) * 0.1;

      if (onTick) {
        onTick(dt, (nowMs - startMs) / 1000);
      }
      this.renderFrame(dt);
      this.rafId = requestAnimationFrame(frame);
    };

    this.rafId = requestAnimationFrame(frame);
  }

  stopLoop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  get fps(): number {
    return this.smoothedFps;
  }

  getStats(): FrameStats {
    return JSON.parse(this.wasm.get_stats_json()) as FrameStats;
  }

  getOutliner(): OutlinerNode[] {
    return JSON.parse(this.wasm.get_outliner_json()) as OutlinerNode[];
  }

  exportSceneJson(name = "3HoloScene"): string {
    return this.wasm.export_scene_json(name);
  }

  dispose(): void {
    this.stopLoop();
    this.wasm.free?.();
  }
}
