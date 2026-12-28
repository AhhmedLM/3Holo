import type { HoloEngine } from "./engine.js";
import { DebugView, ToneMapping, type DebugViewMode, type ToneMappingMode } from "./types.js";

export interface StudioOptions {
  /** Whether the inspector starts expanded (default: `false`; toggle anytime with `F1`). */
  initiallyOpen?: boolean;
  /** Keyboard toggle key (default: `"F1"`). */
  toggleKey?: string;
}

export interface StudioHandle {
  open(): void;
  close(): void;
  toggle(): void;
  dispose(): void;
}

const DEBUG_VIEWS: ReadonlyArray<{ label: string; mode: DebugViewMode }> = [
  { label: "1 Lit", mode: DebugView.Lit },
  { label: "2 Normals", mode: DebugView.Normals },
  { label: "3 Rough", mode: DebugView.Roughness },
  { label: "4 Metal", mode: DebugView.Metallic },
  { label: "5 Albedo", mode: DebugView.Albedo },
  { label: "6 Depth", mode: DebugView.Depth },
  { label: "7 UV", mode: DebugView.Uv },
];

const TONE_MAPPERS: ReadonlyArray<{ label: string; mode: ToneMappingMode }> = [
  { label: "AgX", mode: ToneMapping.AgX },
  { label: "ACES", mode: ToneMapping.AcesFilmic },
  { label: "Reinhard", mode: ToneMapping.Reinhard },
  { label: "Linear", mode: ToneMapping.Linear },
];

/**
 * Attaches the optional **3Holo Studio** live inspector overlay (UE5-grade viewport control).
 *
 * Completely opt-in and tree-shakeable: importing `@3holo/web` without calling `attachStudio`
 * ships zero Studio UI bytes in production builds.
 */
export function attachStudio(engine: HoloEngine, options: StudioOptions = {}): StudioHandle {
  const toggleKey = options.toggleKey ?? "F1";
  let isOpen = options.initiallyOpen ?? false;

  const root = document.createElement("div");
  root.id = "holo3-studio-overlay";
  Object.assign(root.style, {
    position: "fixed",
    top: "14px",
    right: "14px",
    zIndex: "9999",
    fontFamily: "ui-sans-serif, system-ui, -apple-system, sans-serif",
    color: "#e6edf7",
    fontSize: "12px",
    userSelect: "none",
    display: "flex",
    flexDirection: "column",
    alignItems: "flex-end",
    gap: "8px",
  });

  const toggleBtn = document.createElement("button");
  toggleBtn.textContent = "3Holo Studio (F1)";
  Object.assign(toggleBtn.style, {
    background: "rgba(14, 19, 30, 0.88)",
    color: "#7ce6ff",
    border: "1px solid rgba(124, 230, 255, 0.35)",
    borderRadius: "999px",
    padding: "6px 14px",
    fontWeight: "600",
    cursor: "pointer",
    backdropFilter: "blur(10px)",
    boxShadow: "0 6px 20px rgba(0,0,0,0.35)",
  });

  const panel = document.createElement("div");
  Object.assign(panel.style, {
    width: "312px",
    maxHeight: "82vh",
    overflowY: "auto",
    background: "rgba(11, 15, 24, 0.90)",
    border: "1px solid rgba(255, 255, 255, 0.12)",
    borderRadius: "14px",
    padding: "14px",
    backdropFilter: "blur(14px)",
    boxShadow: "0 16px 40px rgba(0,0,0,0.5)",
    display: isOpen ? "flex" : "none",
    flexDirection: "column",
    gap: "12px",
  });

  // 1. Live Profiler Header
  const statsBox = document.createElement("div");
  Object.assign(statsBox.style, {
    background: "rgba(255,255,255,0.04)",
    borderRadius: "10px",
    padding: "10px",
    lineHeight: "1.55",
  });
  panel.appendChild(statsBox);

  // 2. UE5 Debug Buffer View Selector
  const debugSection = makeSection("Viewport Debug Buffer");
  const debugGrid = document.createElement("div");
  Object.assign(debugGrid.style, {
    display: "grid",
    gridTemplateColumns: "repeat(4, 1fr)",
    gap: "4px",
  });
  const debugButtons = new Map<DebugViewMode, HTMLButtonElement>();
  for (const item of DEBUG_VIEWS) {
    const btn = makeChipButton(item.label, () => {
      engine.setDebugView(item.mode);
      syncActiveButtons();
    });
    debugButtons.set(item.mode, btn);
    debugGrid.appendChild(btn);
  }
  debugSection.appendChild(debugGrid);
  panel.appendChild(debugSection);

  // 3. Tone Mapping & Post-Processing Controls
  const postSection = makeSection("Post-Process Volume");
  const tmRow = document.createElement("div");
  Object.assign(tmRow.style, { display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "4px" });
  const tmButtons = new Map<ToneMappingMode, HTMLButtonElement>();
  for (const item of TONE_MAPPERS) {
    const btn = makeChipButton(item.label, () => {
      engine.setPostProcess({ toneMapping: item.mode });
      syncActiveButtons();
    });
    tmButtons.set(item.mode, btn);
    tmRow.appendChild(btn);
  }
  postSection.appendChild(tmRow);

  postSection.appendChild(
    makeSlider("Exposure Bias (EV)", -2.0, 2.0, 0.05, engine.getPostProcess().exposureCompensation, (v) =>
      engine.setPostProcess({ exposureCompensation: v }),
    ),
  );
  postSection.appendChild(
    makeSlider("Bloom Intensity", 0.0, 1.0, 0.02, engine.getPostProcess().bloomIntensity, (v) =>
      engine.setPostProcess({ bloomIntensity: v, bloomEnabled: v > 0.005 }),
    ),
  );
  postSection.appendChild(
    makeSlider("Saturation", 0.0, 1.8, 0.05, engine.getPostProcess().saturation, (v) =>
      engine.setPostProcess({ saturation: v }),
    ),
  );
  panel.appendChild(postSection);

  // 4. Physical Sun Controls
  const sunSection = makeSection("Physical Sun & Atmosphere");
  let sunElevation = 32;
  let sunAzimuth = 40;
  let sunLux = 5000;
  let sunKelvin = 6500;
  const pushSun = () => {
    const elevRad = (sunElevation * Math.PI) / 180;
    const azRad = (sunAzimuth * Math.PI) / 180;
    const r = 16;
    const pos: [number, number, number] = [
      r * Math.cos(elevRad) * Math.sin(azRad),
      r * Math.sin(elevRad),
      r * Math.cos(elevRad) * Math.cos(azRad),
    ];
    engine.setSkyAtmosphere(sunElevation, sunAzimuth, 0.52);
    engine.updateSun(pos, sunLux, sunKelvin);
  };
  sunSection.appendChild(makeSlider("Sun Elevation (°)", 5, 85, 1, sunElevation, (v) => { sunElevation = v; pushSun(); }));
  sunSection.appendChild(makeSlider("Sun Azimuth (°)", -180, 180, 2, sunAzimuth, (v) => { sunAzimuth = v; pushSun(); }));
  sunSection.appendChild(makeSlider("Temperature (K)", 2200, 10000, 100, sunKelvin, (v) => { sunKelvin = v; pushSun(); }));
  panel.appendChild(sunSection);

  // 5. Scene Outliner
  const outlinerSection = makeSection("Scene Outliner");
  const outlinerList = document.createElement("div");
  Object.assign(outlinerList.style, {
    maxHeight: "150px",
    overflowY: "auto",
    display: "flex",
    flexDirection: "column",
    gap: "3px",
  });
  outlinerSection.appendChild(outlinerList);
  panel.appendChild(outlinerSection);

  // 6. Export .3holo Snapshot
  const exportBtn = document.createElement("button");
  exportBtn.textContent = "Export .3holo Scene JSON";
  Object.assign(exportBtn.style, {
    background: "linear-gradient(135deg, #0ea5e9, #6366f1)",
    color: "#ffffff",
    border: "none",
    borderRadius: "8px",
    padding: "8px 10px",
    fontWeight: "600",
    cursor: "pointer",
  });
  exportBtn.addEventListener("click", () => {
    const json = engine.exportSceneJson("3HoloStudioSnapshot");
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "scene.3holo.json";
    a.click();
    URL.revokeObjectURL(url);
  });
  panel.appendChild(exportBtn);

  root.appendChild(toggleBtn);
  root.appendChild(panel);
  document.body.appendChild(root);

  const syncActiveButtons = () => {
    const curDebug = engine.getDebugView();
    for (const [mode, btn] of debugButtons) {
      styleChip(btn, mode === curDebug);
    }
    const curTm = engine.getPostProcess().toneMapping;
    for (const [mode, btn] of tmButtons) {
      styleChip(btn, mode === curTm);
    }
  };
  syncActiveButtons();

  const refreshTelemetry = () => {
    if (!isOpen) return;
    try {
      const stats = engine.getStats();
      const passNames = stats.passes.map((p) => `${p.name}(${p.calls})`).join(" → ");
      statsBox.innerHTML =
        `<div style="display:flex;justify-content:space-between;font-weight:700;color:#7ce6ff">` +
        `<span>${engine.fps.toFixed(0)} FPS</span>` +
        `<span>${engine.backend.toUpperCase()}</span>` +
        `</div>` +
        `<div style="color:#94a3b8;font-size:11px;margin-top:2px">${stats.tier}</div>` +
        `<div style="margin-top:4px">Draw Calls: <b>${stats.draw_calls}</b> · Batches: <b>${stats.instanced_batches}</b> · Instances: <b>${stats.visible_instances}</b></div>` +
        `<div>Tris: <b>${stats.triangles.toLocaleString()}</b> · Lights: <b>${stats.active_lights}</b> · Particles: <b>${stats.particle_count.toLocaleString()}</b></div>` +
        `<div style="color:#64748b;font-size:10px;margin-top:4px;word-break:break-word">${passNames}</div>`;

      const nodes = engine.getOutliner();
      outlinerList.innerHTML = "";
      for (const n of nodes.slice(0, 24)) {
        const row = document.createElement("div");
        Object.assign(row.style, {
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "3px 6px",
          borderRadius: "6px",
          background: "rgba(255,255,255,0.03)",
        });
        const label = document.createElement("span");
        label.textContent = `[${n.kind}] ${n.name}`;
        label.style.color = n.visible ? "#e2e8f0" : "#64748b";

        const visBtn = document.createElement("button");
        visBtn.textContent = n.visible ? "Hide" : "Show";
        Object.assign(visBtn.style, {
          background: "transparent",
          color: "#7ce6ff",
          border: "1px solid rgba(124,230,255,0.25)",
          borderRadius: "4px",
          fontSize: "10px",
          padding: "1px 6px",
          cursor: "pointer",
        });
        visBtn.addEventListener("click", () => {
          engine.commands.setVisible(BigInt(n.handle), !n.visible);
        });

        row.appendChild(label);
        row.appendChild(visBtn);
        outlinerList.appendChild(row);
      }
    } catch {
      // Engine not yet rendered first frame.
    }
  };

  const intervalId = window.setInterval(refreshTelemetry, 350);

  const setOpen = (next: boolean) => {
    isOpen = next;
    panel.style.display = isOpen ? "flex" : "none";
    if (isOpen) refreshTelemetry();
  };

  toggleBtn.addEventListener("click", () => setOpen(!isOpen));

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === toggleKey) {
      e.preventDefault();
      setOpen(!isOpen);
    }
  };
  window.addEventListener("keydown", onKeyDown);

  return {
    open: () => setOpen(true),
    close: () => setOpen(false),
    toggle: () => setOpen(!isOpen),
    dispose: () => {
      window.clearInterval(intervalId);
      window.removeEventListener("keydown", onKeyDown);
      root.remove();
    },
  };
}

function makeSection(title: string): HTMLDivElement {
  const sec = document.createElement("div");
  Object.assign(sec.style, { display: "flex", flexDirection: "column", gap: "6px" });
  const heading = document.createElement("div");
  heading.textContent = title.toUpperCase();
  Object.assign(heading.style, {
    fontSize: "10px",
    letterSpacing: "0.08em",
    fontWeight: "700",
    color: "#94a3b8",
  });
  sec.appendChild(heading);
  return sec;
}

function makeChipButton(label: string, onClick: () => void): HTMLButtonElement {
  const btn = document.createElement("button");
  btn.textContent = label;
  Object.assign(btn.style, {
    borderRadius: "6px",
    padding: "4px 2px",
    fontSize: "10px",
    fontWeight: "600",
    cursor: "pointer",
  });
  btn.addEventListener("click", onClick);
  return btn;
}

function styleChip(btn: HTMLButtonElement, active: boolean): void {
  btn.style.background = active ? "rgba(14, 165, 233, 0.35)" : "rgba(255, 255, 255, 0.05)";
  btn.style.color = active ? "#ffffff" : "#cbd5e1";
  btn.style.border = active
    ? "1px solid rgba(56, 189, 248, 0.85)"
    : "1px solid rgba(255, 255, 255, 0.08)";
}

function makeSlider(
  label: string,
  min: number,
  max: number,
  step: number,
  initial: number,
  onChange: (value: number) => void,
): HTMLDivElement {
  const wrap = document.createElement("div");
  const top = document.createElement("div");
  Object.assign(top.style, {
    display: "flex",
    justifyContent: "space-between",
    fontSize: "11px",
    color: "#cbd5e1",
  });
  const nameSpan = document.createElement("span");
  nameSpan.textContent = label;
  const valSpan = document.createElement("span");
  valSpan.textContent = initial.toFixed(step < 1 ? 2 : 0);
  top.appendChild(nameSpan);
  top.appendChild(valSpan);

  const input = document.createElement("input");
  input.type = "range";
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(initial);
  input.style.width = "100%";
  input.style.accentColor = "#38bdf8";
  input.addEventListener("input", () => {
    const val = Number(input.value);
    valSpan.textContent = val.toFixed(step < 1 ? 2 : 0);
    onChange(val);
  });

  wrap.appendChild(top);
  wrap.appendChild(input);
  return wrap;
}
