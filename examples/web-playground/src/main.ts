import {
  HoloEngine,
  OrbitControls,
  type HoloWasmModule,
  type SceneNode,
} from "@3holo/web";
import { attachStudio } from "@3holo/web/studio";

type DemoMode = "showcase" | "game" | "particles";

async function boot(): Promise<void> {
  const canvas = document.getElementById("viewport") as HTMLCanvasElement | null;
  const loading = document.getElementById("loading");
  const loadingSub = document.getElementById("loading-sub");
  const badge = document.getElementById("backend-badge");
  const statusEl = document.getElementById("game-status");
  const scoreEl = document.getElementById("score-pill");

  if (!canvas) {
    throw new Error("Missing #viewport canvas element");
  }

  // Resolve against document.baseURI so Vite dev & prod serve public/wasm as raw ES modules
  // without Vite intercepting /public paths or bundling both WASM variants together.
  const importRuntime = (relPath: string): Promise<HoloWasmModule> => {
    const fullUrl = new URL(relPath, document.baseURI).href;
    return import(/* @vite-ignore */ fullUrl) as Promise<HoloWasmModule>;
  };

  let engine: HoloEngine;
  try {
    engine = await HoloEngine.create(canvas, {
      loadWebGpu: () => importRuntime("wasm/webgpu/holo3_wasm.js"),
      loadWebGl2: () => importRuntime("wasm/webgl2/holo3_wasm.js"),
    });
  } catch (err) {
    if (loadingSub) {
      loadingSub.textContent = `Init failed: ${String(err)}`;
    }
    throw err;
  }

  if (loading) loading.style.display = "none";
  if (badge) badge.textContent = `WASM · ${engine.backend.toUpperCase()}`;

  // Attach optional UE5-style 3Holo Studio overlay (toggle with F1)
  attachStudio(engine, { initiallyOpen: true });

  // Setup shared world lighting & sky
  engine.setSkyAtmosphere(30, 42, 0.54);
  engine.addSun("KeySun", 5200, [9, 12, 8]);
  engine.addPointLight("CoolFill", 32000, 18, [0.45, 0.78, 1.0], [-6, 4, 4]);
  engine.addPointLight("WarmAccent", 26000, 16, [1.0, 0.72, 0.42], [6, 3.2, 4]);

  // Floor (procedural UE5 studio grid)
  const floorMat = engine.createStudioGridMaterial("StudioFloor", 512, 8, 0.44);
  engine.spawnPlane("Floor", floorMat, [0, 0, 0], [32, 1, 32]);

  // Master PBR material + MaterialInstances (automatic GPU instancing!)
  const masterPbr = engine.createMaterial({
    name: "MasterPBR",
    color: [1, 1, 1, 1],
    metallic: 0.5,
    roughness: 0.3,
  });

  // Showcase nodes
  const showcaseNodes: SceneNode[] = [];
  const metalPalette: Array<[number, number, number, number]> = [
    [0.96, 0.96, 0.98, 1],
    [1.0, 0.78, 0.32, 1],
    [0.95, 0.54, 0.36, 1],
    [0.24, 0.58, 0.98, 1],
    [0.22, 0.85, 0.58, 1],
  ];
  for (let i = 0; i < metalPalette.length; i++) {
    const inst = engine.createMaterialInstance(masterPbr, {
      name: `Metal_${i}`,
      color: metalPalette[i],
      metallic: 0.96,
      roughness: 0.08 + i * 0.18,
    });
    showcaseNodes.push(
      engine.spawnSphere(`MetalSphere_${i}`, inst, [(i - 2) * 1.6, 1.65, -1.2], [1.1, 1.1, 1.1]),
    );
  }

  const neonMat = engine.createMaterial({
    name: "HoloNeon",
    color: [0.1, 0.92, 1.0, 1],
    metallic: 0.3,
    roughness: 0.18,
    emissive: [0.15, 1.4, 2.8],
    emissiveStrength: 1.35,
  });
  const heroTorus = engine.spawnTorus("HeroTorus", neonMat, [-3.0, 1.0, 1.8], [1, 1, 1]);
  showcaseNodes.push(heroTorus);

  // Load real binary .glb animated skeletal character directly in the browser!
  const glbRootHandle = engine.loadGlb("AnimatedCharacter", new Uint8Array(0), [3.2, 0.0, 1.6]);

  // =========================================================================
  // Playable 3D Mini-Game ("Crystal Collector 3D") powered by Rust CharacterController + Spatial Audio
  // =========================================================================
  engine.addPhysicsBox(1, [0, -0.5, 0], [16, 0.5, 16]); // Floor slab
  // Arena platforms / obstacles
  const obstacleMat = engine.createMaterial({
    name: "ArenaBlock",
    color: [0.18, 0.22, 0.3, 1],
    metallic: 0.65,
    roughness: 0.32,
  });
  const obstacles: Array<{ pos: [number, number, number]; scale: [number, number, number] }> = [
    { pos: [-4, 0.5, -4], scale: [2.4, 1.0, 2.4] },
    { pos: [4, 0.75, -3], scale: [2.4, 1.5, 2.4] },
    { pos: [0, 0.4, -7], scale: [3.2, 0.8, 2.0] },
    { pos: [-5, 0.6, 3.5], scale: [2.0, 1.2, 2.0] },
  ];
  const gameNodes: SceneNode[] = [];
  for (let i = 0; i < obstacles.length; i++) {
    const o = obstacles[i];
    const node = engine.spawnBox(`ArenaPlatform_${i}`, obstacleMat, o.pos, o.scale);
    node.setVisible(false);
    gameNodes.push(node);
    engine.addPhysicsBox(10 + i, o.pos, [o.scale[0] * 0.5, o.scale[1] * 0.5, o.scale[2] * 0.5]);
  }

  const playerMat = engine.createMaterial({
    name: "PlayerCore",
    color: [0.22, 0.82, 1.0, 1],
    metallic: 0.85,
    roughness: 0.16,
    clearcoat: 1.0,
    emissive: [0.1, 0.55, 1.0],
    emissiveStrength: 0.8,
  });
  const playerNode = engine.spawnSphere("Player", playerMat, [0, 0.5, 4], [0.9, 0.9, 0.9]);
  playerNode.setVisible(false);
  gameNodes.push(playerNode);

  const crystalMat = engine.createMaterial({
    name: "CrystalGem",
    color: [1.0, 0.78, 0.18, 1],
    metallic: 0.9,
    roughness: 0.12,
    emissive: [1.6, 0.95, 0.15],
    emissiveStrength: 1.3,
  });
  const crystalPositions: Array<[number, number, number]> = [
    [-4, 1.6, -4],
    [4, 2.1, -3],
    [0, 1.4, -7],
    [-5, 1.8, 3.5],
    [5.5, 0.9, 4.0],
    [0, 0.9, 0.0],
  ];
  const crystals: Array<{ tag: number; pos: [number, number, number]; node: SceneNode; collected: boolean }> = [];
  for (let i = 0; i < crystalPositions.length; i++) {
    const pos = crystalPositions[i];
    const tag = 100 + i;
    const node = engine.spawnTorus(`Crystal_${i}`, crystalMat, pos, [0.55, 0.55, 0.55]);
    node.setVisible(false);
    gameNodes.push(node);
    crystals.push({ tag, pos, node, collected: false });
    engine.addTriggerSphere(tag, pos, 0.95);
  }

  // Input keys for Crystal Collector 3D
  const keys = new Set<string>();
  let jumpQueued = false;
  window.addEventListener("keydown", (e) => {
    keys.add(e.code);
    if (e.code === "Space") jumpQueued = true;
  });
  window.addEventListener("keyup", (e) => keys.delete(e.code));

  const orbit = new OrbitControls(canvas);
  let mode: DemoMode = "showcase";
  let collectedCount = 0;

  const btnShowcase = document.getElementById("btn-showcase") as HTMLButtonElement | null;
  const btnGame = document.getElementById("btn-game") as HTMLButtonElement | null;
  const btnParticles = document.getElementById("btn-particles") as HTMLButtonElement | null;

  const setMode = (next: DemoMode) => {
    mode = next;
    btnShowcase?.classList.toggle("active", mode === "showcase");
    btnGame?.classList.toggle("active", mode === "game");
    btnParticles?.classList.toggle("active", mode === "particles");

    const showShowcase = mode === "showcase";
    for (const n of showcaseNodes) n.setVisible(showShowcase);
    engine.commands.setVisible(glbRootHandle, showShowcase);

    const showGame = mode === "game";
    for (const n of gameNodes) n.setVisible(showGame);
    if (showGame) {
      collectedCount = 0;
      for (const c of crystals) {
        c.collected = false;
        c.node.setVisible(true);
      }
      engine.setCharacterPosition([0, 0.1, 5.5]);
      if (scoreEl) {
        scoreEl.style.display = "block";
        scoreEl.textContent = `Crystals: 0 / ${crystals.length}`;
      }
      if (statusEl) {
        statusEl.innerHTML =
          "<b>WASD / Arrows</b> to move · <b>Space</b> to jump · Collect all 6 glowing crystals! (Rust CharacterController + 3D Web Audio)";
      }
    } else if (scoreEl) {
      scoreEl.style.display = "none";
    }

    if (mode === "particles") {
      const count = engine.backend === "webgpu" ? 65_000 : 8_000;
      engine.enableParticles(count, [0, 0.35, 0]);
      heroTorus.setVisible(true);
      heroTorus.setPosition(0, 0.25, 0);
      heroTorus.setRotationEuler(Math.PI * 0.5, 0, 0);
      heroTorus.setScale(2.1, 2.1, 2.1);
      if (statusEl) {
        statusEl.innerHTML = `Simulating <b>${count.toLocaleString()}</b> particles (${engine.backend === "webgpu" ? "WGSL Compute Shader" : "WebGL2 Fallback"}) · Drag to orbit`;
      }
    } else {
      engine.disableParticles();
      if (mode === "showcase") {
        heroTorus.setPosition(-3.0, 1.0, 1.8);
        heroTorus.setScale(1, 1, 1);
        if (statusEl) {
          statusEl.innerHTML =
            "Drag to orbit · Scroll to zoom · Press <b>F1</b> for 3Holo Studio";
        }
      }
    }
  };

  btnShowcase?.addEventListener("click", () => setMode("showcase"));
  btnGame?.addEventListener("click", () => setMode("game"));
  btnParticles?.addEventListener("click", () => setMode("particles"));

  // Main real-time loop
  engine.startLoop((dt, elapsed) => {
    if (mode === "showcase") {
      heroTorus.setRotationEuler(0.7 + elapsed * 0.65, elapsed * 1.1, 0);
      orbit.apply(engine);
    } else if (mode === "particles") {
      orbit.apply(engine);
    } else if (mode === "game") {
      let mx = 0;
      let mz = 0;
      if (keys.has("KeyD") || keys.has("ArrowRight")) mx += 1;
      if (keys.has("KeyA") || keys.has("ArrowLeft")) mx -= 1;
      if (keys.has("KeyS") || keys.has("ArrowDown")) mz += 1;
      if (keys.has("KeyW") || keys.has("ArrowUp")) mz -= 1;
      const len = Math.hypot(mx, mz);
      const speed = 7.5;
      const vx = len > 0 ? (mx / len) * speed : 0;
      const vz = len > 0 ? (mz / len) * speed : 0;

      const res = engine.stepCharacter(vx, vz, jumpQueued, dt);
      jumpQueued = false;

      const [px, py, pz] = res.position;
      playerNode.setPosition(px, py + 0.45, pz);
      playerNode.setRotationEuler(0, elapsed * 2.0, 0);

      // Animate uncollected crystals
      for (const c of crystals) {
        if (!c.collected) {
          c.node.setPosition(c.pos[0], c.pos[1] + Math.sin(elapsed * 3.0 + c.tag) * 0.16, c.pos[2]);
          c.node.setRotationEuler(elapsed * 1.4, elapsed * 2.2, 0);
        }
      }

      // Check Rust BVH trigger pickups
      const hits = engine.queryTriggers([px, py + 0.6, pz], 0.85);
      for (const tag of hits) {
        const gem = crystals.find((c) => c.tag === tag && !c.collected);
        if (gem) {
          gem.collected = true;
          gem.node.setVisible(false);
          collectedCount += 1;
          engine.playSpatialChime(gem.pos, 520 + collectedCount * 95, 0.28);
          if (scoreEl) {
            scoreEl.textContent =
              collectedCount >= crystals.length
                ? `VICTORY! All ${crystals.length} Crystals Collected!`
                : `Crystals: ${collectedCount} / ${crystals.length}`;
          }
        }
      }

      // Smooth third-person chase camera
      engine.setCameraLookAt([px, py + 4.8, pz + 8.8], [px, py + 0.8, pz], 52);
    }
  });
}

void boot();
