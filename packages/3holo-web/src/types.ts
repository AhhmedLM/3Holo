/** 3D vector tuple `[x, y, z]`. */
export type Vec3 = readonly [number, number, number];

/** Unit quaternion tuple `[x, y, z, w]`. */
export type Quat = readonly [number, number, number, number];

/** Linear RGBA color tuple `[r, g, b, a]`. */
export type ColorRGBA = readonly [number, number, number, number];

/** Tone mapping operator matching `holo3_world::ToneMapping`. */
export const ToneMapping = {
  AgX: 0,
  AcesFilmic: 1,
  Reinhard: 2,
  Linear: 3,
} as const;
export type ToneMappingMode = (typeof ToneMapping)[keyof typeof ToneMapping];

/** UE5-style viewport debug buffer visualizations matching `holo3_render::DebugView`. */
export const DebugView = {
  Lit: 0,
  Normals: 1,
  Roughness: 2,
  Metallic: 3,
  Albedo: 4,
  Depth: 5,
  Uv: 6,
} as const;
export type DebugViewMode = (typeof DebugView)[keyof typeof DebugView];

/** Procedural primitive mesh kinds accepted by `holo3-wasm`. */
export const PrimitiveKind = {
  Box: 0,
  Sphere: 1,
  Plane: 2,
  Torus: 3,
  Cylinder: 4,
} as const;
export type PrimitiveKindId = (typeof PrimitiveKind)[keyof typeof PrimitiveKind];

/** Active WebGPU / WebGL2 backend selected by the Dual-WASM loader. */
export type BackendKind = "webgpu" | "webgl2";

/** Executed pass entry inside the Render Dependency Graph (RDG). */
export interface ExecutedPass {
  kind: string;
  name: string;
  calls: number;
}

/** Real-time frame telemetry emitted by `holo3-render` for 3Holo Studio. */
export interface FrameStats {
  tier: string;
  adapter_name: string;
  draw_calls: number;
  instanced_batches: number;
  visible_instances: number;
  triangles: number;
  particle_count: number;
  active_lights: number;
  passes: ExecutedPass[];
}

/** Live scene node entry emitted by `holo3-wasm` for 3Holo Studio Outliner. */
export interface OutlinerNode {
  handle: string;
  name: string;
  parent: string | null;
  visible: boolean;
  position: [number, number, number];
  kind: "Mesh" | "Camera" | "Light" | "Group";
}

/** Options for creating a physical PBR master material. */
export interface PbrMaterialOptions {
  name?: string;
  color?: ColorRGBA;
  metallic?: number;
  roughness?: number;
  clearcoat?: number;
  emissive?: Vec3;
  emissiveStrength?: number;
}

/** Options for creating a lightweight UE5-style MaterialInstance (zero shader recompilation). */
export interface MaterialInstanceOptions {
  name?: string;
  color?: ColorRGBA;
  metallic?: number;
  roughness?: number;
  clearcoat?: number;
}

/** Live Post-Processing volume configuration. */
export interface PostProcessConfig {
  toneMapping: ToneMappingMode;
  bloomEnabled: boolean;
  fxaaEnabled: boolean;
  exposureCompensation: number;
  bloomIntensity: number;
  bloomThreshold: number;
  saturation: number;
  contrast: number;
}

/** Raw wasm-bindgen `HoloWasmApp` contract compiled from `crates/holo3-wasm`. */
export interface HoloWasmAppHandle {
  resize(width: number, height: number): void;
  add_studio_grid_material(name: string, size: number, cells: number, roughness: number): bigint;
  add_pbr_material(
    name: string,
    r: number,
    g: number,
    b: number,
    a: number,
    metallic: number,
    roughness: number,
    clearcoat: number,
    emissiveR: number,
    emissiveG: number,
    emissiveB: number,
    emissiveStrength: number,
  ): bigint;
  add_material_instance(
    name: string,
    parentHandle: bigint,
    r: number,
    g: number,
    b: number,
    a: number,
    metallic: number,
    roughness: number,
    clearcoat: number,
  ): bigint;
  spawn_primitive(
    kind: number,
    name: string,
    matHandle: bigint,
    isInstance: boolean,
    px: number,
    py: number,
    pz: number,
    sx: number,
    sy: number,
    sz: number,
  ): bigint;
  despawn_node(handle: bigint): number;
  add_sun(name: string, lux: number, px: number, py: number, pz: number): bigint;
  add_point_light(
    name: string,
    lumens: number,
    range: number,
    r: number,
    g: number,
    b: number,
    px: number,
    py: number,
    pz: number,
  ): bigint;
  set_sky_atmosphere(sunElevationDeg: number, sunAzimuthDeg: number, ambient: number): void;
  enable_particles(count: number, x: number, y: number, z: number): void;
  disable_particles(): void;
  register_glb_template(bytes: Uint8Array): number;
  instantiate_glb(
    templateId: number,
    name: string,
    px: number,
    py: number,
    pz: number,
    qx: number,
    qy: number,
    qz: number,
    qw: number,
    sx: number,
    sy: number,
    sz: number,
  ): bigint;
  load_glb(name: string, bytes: Uint8Array, px: number, py: number, pz: number): bigint;
  clone_node(
    sourceHandle: bigint,
    name: string,
    px: number,
    py: number,
    pz: number,
    qx: number,
    qy: number,
    qz: number,
    qw: number,
    sx: number,
    sy: number,
    sz: number,
  ): bigint;
  create_instanced_batch(
    kind: number,
    name: string,
    matHandle: bigint,
    isInstance: boolean,
    count: number,
    castShadows: boolean,
  ): bigint;
  create_instanced_batch_sphere(
    name: string,
    segments: number,
    rings: number,
    matHandle: bigint,
    isInstance: boolean,
    count: number,
    castShadows: boolean,
  ): bigint;
  update_instanced_matrices(batchHandle: bigint, matrices: Float32Array): number;
  update_instanced_trs(batchHandle: bigint, trs: Float32Array): number;
  update_instanced_positions_scales(batchHandle: bigint, posScales: Float32Array): number;
  update_instanced_colors(batchHandle: bigint, colors: Float32Array): number;
  set_instanced_batch_visible(batchHandle: bigint, visible: boolean): boolean;
  remove_instanced_batch(batchHandle: bigint): boolean;
  execute_commands(opcodes: Uint32Array, floats: Float32Array): number;
  raycast_screen(ndcX: number, ndcY: number): bigint;
  add_physics_box(
    tag: number,
    cx: number,
    cy: number,
    cz: number,
    hx: number,
    hy: number,
    hz: number,
  ): void;
  add_trigger_sphere(tag: number, cx: number, cy: number, cz: number, radius: number): void;
  set_character_position(x: number, y: number, z: number): void;
  step_character(velX: number, velZ: number, jump: boolean, dt: number): Float32Array;
  query_triggers(x: number, y: number, z: number, radius: number): Uint32Array;
  play_spatial_chime(x: number, y: number, z: number, freqHz: number, durationS: number): void;
  render_frame(dt: number): void;
  get_stats_json(): string;
  get_outliner_json(): string;
  export_scene_json(name: string): string;
  free?(): void;
}

/** ES module exported by `wasm-bindgen --target web`. */
export interface HoloWasmModule {
  default: (moduleOrPath?: unknown) => Promise<unknown>;
  HoloWasmApp: {
    create(canvas: HTMLCanvasElement, width: number, height: number): Promise<HoloWasmAppHandle>;
  };
}
