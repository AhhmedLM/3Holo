import type {
  ColorRGBA,
  DebugViewMode,
  HoloWasmAppHandle,
  PostProcessConfig,
  Quat,
  Vec3,
} from "./types.js";

const CMD_SET_TRANSFORM = 1;
const CMD_SET_VISIBLE = 2;
const CMD_SET_MATERIAL = 3;
const CMD_SET_CAMERA_LOOK_AT = 4;
const CMD_SET_POSTFX = 5;
const CMD_SET_DEBUG_VIEW = 6;
const CMD_SET_SUN = 7;
const CMD_SET_EXPOSURE = 8;
const CMD_SET_TRANSFORMS_BULK = 9;

const MASK_U32 = 0xffff_ffffn;

/**
 * Reusable zero-GC batched command buffer packing per-frame scene mutations into
 * two flat typed arrays (`Uint32Array` + `Float32Array`) flushed in ONE JS->WASM call.
 */
export class CommandBuffer {
  private u32Buf: Uint32Array;
  private f32Buf: Float32Array;
  private u32Len = 0;
  private f32Len = 0;

  constructor(initialU32 = 1024, initialF32 = 2048) {
    this.u32Buf = new Uint32Array(initialU32);
    this.f32Buf = new Float32Array(initialF32);
  }

  get isEmpty(): boolean {
    return this.u32Len === 0;
  }

  setTransform(handle: bigint, pos: Vec3, rot: Quat, scale: Vec3): void {
    this.pushU32(CMD_SET_TRANSFORM, Number(handle & MASK_U32), Number((handle >> 32n) & MASK_U32));
    this.pushF32(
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
  }

  setVisible(handle: bigint, visible: boolean): void {
    this.pushU32(
      CMD_SET_VISIBLE,
      Number(handle & MASK_U32),
      Number((handle >> 32n) & MASK_U32),
      visible ? 1 : 0,
    );
  }

  setMaterial(
    handle: bigint,
    color: ColorRGBA,
    metallic: number,
    roughness: number,
    clearcoat: number,
    emissiveStrength: number,
  ): void {
    this.pushU32(CMD_SET_MATERIAL, Number(handle & MASK_U32), Number((handle >> 32n) & MASK_U32));
    this.pushF32(
      color[0],
      color[1],
      color[2],
      color[3],
      metallic,
      roughness,
      clearcoat,
      emissiveStrength,
    );
  }

  setCameraLookAt(eye: Vec3, target: Vec3, fovDegrees: number): void {
    this.pushU32(CMD_SET_CAMERA_LOOK_AT);
    this.pushF32(eye[0], eye[1], eye[2], target[0], target[1], target[2], fovDegrees);
  }

  setPostProcess(cfg: PostProcessConfig): void {
    this.pushU32(
      CMD_SET_POSTFX,
      cfg.toneMapping,
      cfg.bloomEnabled ? 1 : 0,
      cfg.fxaaEnabled ? 1 : 0,
    );
    this.pushF32(
      cfg.exposureCompensation,
      cfg.bloomIntensity,
      cfg.bloomThreshold,
      cfg.saturation,
      cfg.contrast,
    );
  }

  setDebugView(mode: DebugViewMode): void {
    this.pushU32(CMD_SET_DEBUG_VIEW, mode);
  }

  setSun(handle: bigint, pos: Vec3, lux: number, kelvin: number): void {
    this.pushU32(CMD_SET_SUN, Number(handle & MASK_U32), Number((handle >> 32n) & MASK_U32));
    this.pushF32(pos[0], pos[1], pos[2], lux, kelvin);
  }

  setExposure(ev100: number): void {
    this.pushU32(CMD_SET_EXPOSURE);
    this.pushF32(ev100);
  }

  /**
   * Packs `count` node transforms under one `CMD_SET_TRANSFORMS_BULK` header.
   * `trsFloats` must hold `10 * handles.length` floats (`[px,py,pz, qx,qy,qz,qw, sx,sy,sz]`).
   */
  setTransformsBulk(handles: readonly bigint[], trsFloats: Float32Array): void {
    const count = Math.min(handles.length, Math.floor(trsFloats.length / 10));
    if (count === 0) return;

    const uNeeded = this.u32Len + 2 + count * 2;
    if (uNeeded > this.u32Buf.length) {
      const next = new Uint32Array(Math.max(uNeeded, this.u32Buf.length * 2));
      next.set(this.u32Buf);
      this.u32Buf = next;
    }
    this.u32Buf[this.u32Len++] = CMD_SET_TRANSFORMS_BULK;
    this.u32Buf[this.u32Len++] = count >>> 0;
    for (let i = 0; i < count; i++) {
      const h = handles[i];
      this.u32Buf[this.u32Len++] = Number(h & MASK_U32) >>> 0;
      this.u32Buf[this.u32Len++] = Number((h >> 32n) & MASK_U32) >>> 0;
    }

    const fCount = count * 10;
    const fNeeded = this.f32Len + fCount;
    if (fNeeded > this.f32Buf.length) {
      const next = new Float32Array(Math.max(fNeeded, this.f32Buf.length * 2));
      next.set(this.f32Buf);
      this.f32Buf = next;
    }
    this.f32Buf.set(trsFloats.subarray(0, fCount), this.f32Len);
    this.f32Len += fCount;
  }

  /** Flushes all queued commands into Rust/WASM in a single boundary call and resets cursors. */
  flush(app: HoloWasmAppHandle): number {
    if (this.u32Len === 0) {
      return 0;
    }
    const executed = app.execute_commands(
      this.u32Buf.subarray(0, this.u32Len),
      this.f32Buf.subarray(0, this.f32Len),
    );
    this.u32Len = 0;
    this.f32Len = 0;
    return executed;
  }

  private pushU32(...values: number[]): void {
    const needed = this.u32Len + values.length;
    if (needed > this.u32Buf.length) {
      const next = new Uint32Array(Math.max(needed, this.u32Buf.length * 2));
      next.set(this.u32Buf);
      this.u32Buf = next;
    }
    for (let i = 0; i < values.length; i++) {
      this.u32Buf[this.u32Len++] = values[i] >>> 0;
    }
  }

  private pushF32(...values: number[]): void {
    const needed = this.f32Len + values.length;
    if (needed > this.f32Buf.length) {
      const next = new Float32Array(Math.max(needed, this.f32Buf.length * 2));
      next.set(this.f32Buf);
      this.f32Buf = next;
    }
    for (let i = 0; i < values.length; i++) {
      this.f32Buf[this.f32Len++] = values[i];
    }
  }
}
