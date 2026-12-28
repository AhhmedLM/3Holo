import type { BackendKind, HoloWasmModule } from "./types.js";

/** Configuration for the Dual-WASM Dynamic Loader. */
export interface DualWasmLoaderOptions {
  /** Dynamic importer returning the slim WebGPU WASM module (`holo3_wasm` built with `--features webgpu`). */
  loadWebGpu?: () => Promise<HoloWasmModule>;
  /** Dynamic importer returning the WebGL2 fallback WASM module (`holo3_wasm` built with `--features webgl`). */
  loadWebGl2?: () => Promise<HoloWasmModule>;
  /** Override automatic browser capability detection (`"auto"` by default). */
  preferredBackend?: "auto" | BackendKind;
}

export interface LoadedWasmRuntime {
  backend: BackendKind;
  module: HoloWasmModule;
}

/** Detects whether the current browser exposes a working WebGPU adapter. */
export async function detectWebGpuSupport(): Promise<boolean> {
  if (typeof navigator === "undefined") {
    return false;
  }
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return false;
  }
  try {
    const adapter = await gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

/**
 * Dual-WASM Dynamic Loader: streams ONLY the slim `webgpu` WASM binary on modern browsers
 * (avoiding WebGL2 shader translation bloat), or falls back seamlessly to `webgl2`.
 */
export async function loadHoloWasm(options: DualWasmLoaderOptions): Promise<LoadedWasmRuntime> {
  const pref = options.preferredBackend ?? "auto";
  const hasWebGpu = pref === "webgl2" ? false : await detectWebGpuSupport();

  if ((pref === "webgpu" || (pref === "auto" && hasWebGpu)) && options.loadWebGpu) {
    try {
      const mod = await options.loadWebGpu();
      await mod.default();
      return { backend: "webgpu", module: mod };
    } catch (err) {
      if (pref === "webgpu" || !options.loadWebGl2) {
        throw err;
      }
      // Graceful downgrade to WebGL2 bundle if WebGPU initialization fails at runtime.
    }
  }

  if (options.loadWebGl2) {
    const mod = await options.loadWebGl2();
    await mod.default();
    return { backend: "webgl2", module: mod };
  }

  if (options.loadWebGpu) {
    const mod = await options.loadWebGpu();
    await mod.default();
    return { backend: "webgpu", module: mod };
  }

  throw new Error(
    "@3holo/web: DualWasmLoader requires at least one of `loadWebGpu` or `loadWebGl2`.",
  );
}
