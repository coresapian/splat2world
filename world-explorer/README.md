# splat2world World Explorer

Web app that opens a splat2world run output in the browser and lets a person move around inside it.

## Run

```
npm install
npm run dev      # http://localhost:5173/
npm run build    # static production build in dist/
```

The Vite dev and preview servers bind 0.0.0.0, so while they run the
page is reachable from the whole local network, not just localhost.

## Open a scene

- No parameter: bundled real sample (see `public/sample/manifest.json`).
- `?scene=<folder>` — folder served next to the app / at that URL, expected layout:
  `visuals/scene.spz` (loaded first; `visuals/scene.ply` is the fallback), `geometry/high_quality_mesh.glb`, `geometry/collision_mesh.glb`, `metadata.json` (mesh, collision and metadata are optional; splat is required).
  Example for a splat2world run copied or symlinked into `public/runs/smoke/`:
  `http://localhost:5173/?scene=runs/smoke/`
- `?scene=<file.ply|file.ksplat|file.splat|file.spz|file.sog|file.rad>` — load that splat file directly. For a chunked RAD file, add `&paged=1` to stream it with paged level of detail (see Web delivery formats below).
- Overrides: `?splat=`, `?mesh=`, `?collision=` (empty value disables that layer), `?mode=walk`.

## Controls

Click the world to lock the pointer. Mouse look, W A S D move, Space / Control (or E / Q, PgUp / PgDn) up/down in fly mode, Shift fast, mouse wheel or + / - / R changes base speed.
Keys/buttons: F fly/walk, M mesh overlay, N wireframe, B splat on/off.

## Stack (all prebuilt libraries, versions as installed)

- vite 6.4.1 + TypeScript 5.8.3 (dev server / build; build runs tsc --noEmit first)
- three 0.180.0 (exact pin, paired with Spark per Spark's own documentation) — scene, GLTFLoader for the GLB files, PointerLockControls
- @sparkjsdev/spark 2.4.0 — Gaussian splat rendering (SparkRenderer + SplatMesh, no Viewer class; loads .ply including compressed PLY, .spz, .splat, .ksplat, .sog; splats are real three.js objects in the same scene as the GLB meshes, with streamed level of detail)
- three-mesh-bvh 0.10.0 — movement chat's fast collision raycasts and capsule shapecast

Switched 2026-11-30 on the research/coordinator pick: @mkkellogg/gaussian-splats-3d was dropped (dormant, last publish January 2025, its README points users to Spark, no streamed level of detail). The first version ran on it and passed the same headless check; the Spark version is the current one.

Scene folders load in a fixed order through the same ?scene= parameter: `visuals/scene.spz` first (Spark reads it natively and it is roughly 10x smaller), then `visuals/scene.ply`, `scene.splat`, and `scene.ksplat` as fallbacks. Raw .ply is about 250 MB per million splats; convert offline with the splat-transform tool to make the .spz web copy.

## Web delivery formats (hybrid, adopted 2026-11-30)

- **Default web copy: SPZ.** Scene folders load `visuals/scene.spz` first and fall back to the PLY (see above); convert offline with the splat-transform tool.
- **Large scenes (over 2,000,000 Gaussians): RAD with paged streaming.** Load the chunked RAD file directly and add `&paged=1`, e.g. `?scene=<file.rad>&paged=1`. The bundle is a small header `.rad` plus `.radc` chunk files and must be served over HTTP with range-request support (the Vite dev server does this natively). Build the RAD from the scene PLY with Spark's own `build-lod` tool (`--quality --rad-chunked`).
- Single-file `.sog` also loads directly, but SOG is not a delivery format we generate (quality, below). Streamed SOG (`lod-meta.json` bundles) is not supported by Spark 2.4.0 at all, so the loader does not accept `.json` scene files.

Measured basis, on the 1,755,181-Gaussian smoke scene in this same renderer (PSNR against the PLY render): SPZ 32.2 MB and 45.31 dB; RAD 72.8 MB, first frame in 0.137 s after about 2.0 MB transferred with paged streaming, 36.88 dB non-paged; SOG 21.0 MB but only 27.58 dB, rejected on quality despite being smallest.

Our code is glue only: `index.html` (HUD), `src/main.ts` (scene loading, toggles, HUD, spawn), `src/movement.js` (the movement and collision module, fly + walk). Everything that renders is library code.

## Movement interface (agreed with movement chat c1198054)

App exposes `window.__worldExplorer = { THREE, scene, camera, renderer, sparkRenderer, splatMesh, highQualityMesh, collisionMesh }` (the last three via getters / assignment as the assets load; there is no `splatViewer` key).

Movement is imported from `src/movement.js`:

```
createMovement({ camera, domElement, getCollisionMesh, getHighQualityMesh, spawn, eyeHeight })
  -> { update(dt), setMode('fly'|'walk'), getMode(), setSpeed(m), getSpeed(), dispose(), controls }
```

Status 2026-11-30: the movement chat's module HAS landed in `src/movement.js` and is integrated. It provides fly + walk, ground following by three-mesh-bvh accelerated down-raycast, capsule wall collision (shapecast), step/slope handling, spawn fallback to scene centre, wheel and Equal/Minus/R speed keys. One app-side fix was applied to it: its KeyF speed-down binding conflicted with the app's F fly/walk toggle, so speed keys are Equal/Minus/R (wheel unchanged). F stays reserved for fly/walk.

Movement limits, stated plainly: walk/collision code is written and builds, but is untested against a real collision mesh — the sample scene has no GLB, and no splat2world run output existed yet at build time.

## Sample used for testing

Bonsai, from the Hugging Face dataset `dylanebert/3dgs`, file `bonsai/bonsai-7k-mini.splat` (8,734,592 bytes, about 273k splats). This is the real Mip-NeRF 360 bonsai capture trained by the INRIA Gaussian Splatting project — a real published sample, not generated test data. The full .ply of the same scene is 287 MB, so the mini .splat conversion is bundled for fast local testing; the app's scene-folder path loads the splat2world output folder directly (scene.spz first, scene.ply as fallback).

Note: the library author's demo-data zip at projects.markkellogg.org was downloaded first (510 MB) but was not used — the download did not verify as a readable zip on this machine, so the Hugging Face single file above was used instead and verified byte-for-byte against the dataset listing.

## Untested

- A real splat2world run output (none existed on ai-gpu at build time: no output-smoke/ or output-full/ yet). The folder layout above follows the task spec.
- Pointer-lock movement feel and walk-mode ground following on a real collision mesh (no GLB in the sample; mesh toggles disable themselves when no mesh loads).
- Performance on the large outdoor village scene.

## Deployment note

Behind `deploy/world-explorer.nginx`, `metadata.json` is denied at
any path (it records the training machine's absolute paths). For
scenes served from `/scenes/` on that deployment, the viewer's
metadata features - the `seed_pos` spawn and the metadata
Gaussian-count fallback - therefore never apply; the spawn falls
back to the splat bounding box. Scenes served any other way are
unaffected.

## Dependency note

`package.json` pins `rollup` to 4.52.5 through npm `overrides`.
The override predates this note and its original reason was not
recorded in the repository; its effect is to force rollup 4.52.5
for every transitive consumer instead of whatever Vite 6.4.1's
ranges would resolve. The production build is verified with the
override in place (`npm install` plus `npm run build`, 2026-11-30).
Remove it only with a fresh install and build to prove the resolved
rollup still works.
