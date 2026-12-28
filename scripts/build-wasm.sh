#!/usr/bin/env bash
set -euo pipefail

# Builds both Dual-WASM bundles (slim WebGPU + WebGL2 fallback) using release-wasm profile
# (opt-level = "z", LTO, wasm-opt -Oz) and generates JS/TS bindings via wasm-bindgen.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/examples/web-playground/public/wasm}"

mkdir -p "$OUT_DIR/webgpu" "$OUT_DIR/webgl2"

build_variant() {
  local variant="$1"
  local feature="$2"
  echo "==> Building holo3-wasm ($variant: --features $feature)..."
  cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p holo3-wasm \
    --target wasm32-unknown-unknown \
    --profile release-wasm \
    --no-default-features \
    --features "$feature"

  local wasm_in="$ROOT_DIR/target/wasm32-unknown-unknown/release-wasm/holo3_wasm.wasm"
  local dest="$OUT_DIR/$variant"
  rm -rf "$dest"
  mkdir -p "$dest"

  wasm-bindgen \
    --target web \
    --remove-name-section \
    --remove-producers-section \
    --out-dir "$dest" \
    --out-name "holo3_wasm" \
    "$wasm_in"

  if command -v wasm-opt >/dev/null 2>&1; then
    local wopt_ver
    wopt_ver=$(wasm-opt --version | awk '{print $3}' | cut -d. -f1)
    if [[ "$wopt_ver" =~ ^[0-9]+$ ]] && (( wopt_ver >= 117 )); then
      echo "==> Optimizing $variant WASM with wasm-opt v${wopt_ver} -Oz..."
      wasm-opt -Oz \
        --strip-debug \
        --strip-producers \
        --dce \
        --enable-bulk-memory \
        --enable-nontrapping-float-to-int \
        --enable-sign-ext \
        --enable-mutable-globals \
        --enable-reference-types \
        --enable-multivalue \
        "$dest/holo3_wasm_bg.wasm" -o "$dest/holo3_wasm_bg.wasm"
    else
      echo "==> Skipping legacy wasm-opt v${wopt_ver:-unknown} (< 117); using LLVM release-wasm opt-level=z + strip output directly."
    fi
  fi

  local raw_kb
  raw_kb=$(( $(wc -c < "$dest/holo3_wasm_bg.wasm") / 1024 ))
  local gz_kb
  gz_kb=$(( $(gzip -9 -c "$dest/holo3_wasm_bg.wasm" | wc -c) / 1024 ))
  local js_kb
  js_kb=$(( $(wc -c < "$dest/holo3_wasm.js") / 1024 ))
  echo "✓ $variant bundle ready: ${raw_kb} KB raw / ${gz_kb} KB gzip (JS: ${js_kb} KB)"
}

build_variant "webgpu" "webgpu"
build_variant "webgl2" "webgl"
