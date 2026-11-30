# splat2world World Explorer

Web app that opens a splat2world run output in the browser and lets a person move around inside it.

## Run

```
npm install
npm run dev      # http://localhost:5173/
npm run build    # static production build in dist/
```

## Open a scene

- No parameter: bundled real sample (see `public/sample/manifest.json`).
- `?scene=<folder>` — folder served next to the app / at that URL, expected layout:
  `visuals/scene.ply`, `geometry/high_quality_mesh.glb`, `geometry/collision_mesh.glb`, `metadata.json` (mesh, collision and metadata are optional; splat is required).
  Example for a splat2world run copied or symlinked into `public/runs/smoke/`:
  `http://localhost:5173/?scene=runs/smoke/`
- `?scene=<file.ply|file.ksplat|file.splat>` — load that splat file directly.
- Overrides: `?splat=`, `?mesh=`, `?collision=` (empty value disables that layer), `?mode=walk`.

## Controls

Click the world to lock the pointer. Mouse look, W A S D move, Space / Control up/down in fly mode, Shift fast, mouse wheel changes base speed.
Keys/buttons: F fly/walk, M mesh overlay, N wireframe, B splat on/off.

## Stack (all prebuilt libraries, versions as installed)

- vite 6.4.1 + TypeScript 5.8.3 (dev server / build; build runs tsc --noEmit first)
- three 0.180.0 (exact pin, paired with Spark per Spark's own documentation) — scene, GLTFLoader for the GLB files, PointerLockControls
- @sparkjsdev/spark 2.4.0 — Gaussian splat rendering (SparkRenderer + SplatMesh, no Viewer class; loads .ply including compressed PLY, .spz, .splat, .ksplat, .sog; splats are real three.js objects in the same scene as the GLB meshes, with streamed level of detail)
- three-mesh-bvh 0.10.0 — movement chat's fast collision raycasts and capsule shapecast

Switched 2026-11-30 on the research/coordinator pick: @mkkellogg/gaussian-splats-3d was dropped (dormant, last publish January 2025, its README points users to Spark, no streamed level of detail). The first version ran on it and passed the same headless check; the Spark version is the current one.

Scene folders also accept a compressed version with no code change: if visuals/scene.ply fails to load, the app tries visuals/scene.spz, then scene.splat, then scene.ksplat through the same ?scene= parameter. Raw .ply is about 250 MB per million splats; .spz is roughly 10x smaller (convert offline with the splat-transform tool).

Our code is glue only: `index.html` (HUD), `src/main.ts` (scene loading, toggles, HUD, spawn), `src/movement.js` (fallback movement). Everything that renders is library code.

## Movement interface (agreed with movement chat c1198054)

App exposes `window.__worldExplorer = { THREE, scene, camera, renderer, splatViewer, highQualityMesh, collisionMesh }`.

Movement is imported from `src/movement.js`:

```
createMovement({ scene, camera, renderer, domElement, getCollisionMesh, getHighQualityMesh, spawn, eyeHeight })
  -> { update(dt), setMode('fly'|'walk'), getMode(), setSpeed(m), getSpeed(), dispose(), controls }
```

Status 2026-11-30: the movement chat's module HAS landed in `src/movement.js` and is integrated. It provides fly + walk, ground following by three-mesh-bvh accelerated down-raycast, capsule wall collision (shapecast), step/slope handling, spawn fallback to scene centre, wheel and Equal/Minus/R speed keys. One app-side fix was applied to it: its KeyF speed-down binding conflicted with the app's F fly/walk toggle, so speed keys are Equal/Minus/R (wheel unchanged). F stays reserved for fly/walk.

Movement limits, stated plainly: walk/collision code is written and builds, but is untested against a real collision mesh — the sample scene has no GLB, and no splat2world run output existed yet at build time.

## Sample used for testing

Bonsai, from the Hugging Face dataset `dylanebert/3dgs`, file `bonsai/bonsai-7k-mini.splat` (8,734,592 bytes, about 273k splats). This is the real Mip-NeRF 360 bonsai capture trained by the INRIA Gaussian Splatting project — a real published sample, not generated test data. The full .ply of the same scene is 287 MB, so the mini .splat conversion is bundled for fast local testing; the app's scene-folder path loads .ply directly, which is the splat2world output format.

Note: the library author's demo-data zip at projects.markkellogg.org was downloaded first (510 MB) but was not used — the download did not verify as a readable zip on this machine, so the Hugging Face single file above was used instead and verified byte-for-byte against the dataset listing.

## Untested

- A real splat2world run output (none existed on ai-gpu at build time: no output-smoke/ or output-full/ yet). The folder layout above follows the task spec.
- Pointer-lock movement feel and walk-mode ground following on a real collision mesh (no GLB in the sample; mesh toggles disable themselves when no mesh loads).
- Performance on the large outdoor village scene.
