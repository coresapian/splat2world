# splat2world prop subprocess prototype: RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Prototype first in Blender on one object, spec from what works."
Object: the circular concrete tower under construction at the centre of the DJI Mini 4 Pro orbit scene
(round flat top slab, cylindrical central core, ring of round columns, circular base ring, sitting in an excavated pit).

Blender version note: the user said Blender 5.3; the Mac has **Blender 5.2.2 LTS** (`/opt/homebrew/bin/blender`,
build 2026-09-15). Nothing was installed or upgraded. All Blender work ran headless in Mac tmux session `propproto`.

Source mesh (untouched): the GPU workstation `<DATA_ROOT>/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply`,
19,301,077 vertices (float x/y/z only), 38,982,897 faces, 705 MB on disk (738 MB as stated). The full run
(`output-full`) was not touched.

## Step 1: locating the tower (the GPU workstation, numpy, scripts/analyze*.py)

The mesh is in the COLMAP frame, which is tilted: no single axis is "up", and my first two attempts
(axis-aligned slices, then a camera-image-up average) gave inconsistent profiles. What settled it:

1. Camera parsing verified by reprojection: with the standard COLMAP world-to-camera convention,
   85,085 of 106,380 sparse points project inside frame_000001 (3775x2123, f=2845.07). Parsing is correct.
2. RANSAC plane fit over a 1,484,699-vertex stride sample of the full mesh (300 iterations, 0.12 inlier band):
   largest plane = the site ground, 269,342 inliers, refined normal (-0.0163, 0.5559, 0.8311), plane offset -2.6369.
   Sign check against the cameras flipped it: true up **U = (0.0163, -0.5559, -0.8311)**, height H(p) = U.p + 2.6369.
   Cameras sit at H = +1.98..+5.98 (above ground, correct), sparse-point median height = -0.03 (on the ground, correct).
3. Tower centre: least-squares intersection of all 153 camera viewing rays (the orbit look-at point):
   world (0.005, 0.081, 2.496), median ray miss 0.358. In the ground frame that is horizontal (u, v) = (0.04, 1.32), H = 0.518.
4. Radial profiles around that centre confirmed the structure, matching the photos:
   - central core: cylinder radius ~0.85, H 0.6 to ~1.1 (nothing above H 1.1 within radius 7)
   - top slab: disc radius ~2.75, top surface at H 0.05..0.35
   - columns / base ring band: H -0.6..-0.25, radius 2.0..3.0
   - pit walls: H -1.2..-0.6, radius 3.5..6.5 (outside the crop)

## Step 2: the crop (the GPU workstation, scripts/crop.py)

Vertical cylinder in the ground frame: centre (u, v) = (0.04, 1.32), **radius 3.1** (slab radius 2.75 + 0.35 margin),
**H from -1.7 to +1.35** (pit bottom/base below -1.2 is mostly open air between columns; core top is 1.1, plus margin).
Faces kept only when all 3 vertices are inside.

- Crop vertices: **3,804,371**; crop faces: **7,638,004**
- Crop world bounds: min (-3.103, -2.122, 1.222), max (3.091, 3.030, 4.815)
- File: `tower_crop.ply`, 144,946,868 bytes (also on the GPU workstation in `splat2world-run/prop-prototype/`)
- Known contamination, stated plainly: the cylinder also contains the ground/pit surface inside radius 3.1
  (a real subprocess would start from the segmented object, not a cylinder; see the draft spec).

Transfer: the GPU workstation -> this VM (scp, 69 s) -> Mac `<LOCAL_FOLDER>/` (scp, 94 s). Direct route not needed.

## Step 3: sharp-edge set (the GPU workstation, scripts/sharp_edges.py)

Face-normal angles for all 11,454,374 interior edges of the crop:

- angle >= 25 deg: 4,495,269 edges (39%)
- angle >= 35 deg: 3,267,680 edges (29%)
- angle >= 50 deg: 2,067,702 edges (18%)

At triangle scale this mesh is noisy everywhere, so a raw face-angle threshold does **not** isolate the true
creases (slab rim, core top rim). 600,000 sample points (endpoints + midpoints of >=35 deg edges, subsampled)
were saved as `sharp_points_local.npy` in the prop-local frame and used for the crease transfer attempt below.

## Step 4: Blender prototype (Mac, scripts/blender_prop_prototype.py)

Pipeline as ordered: import crop, transform both copies into the prop-local frame (tower centre at origin,
up = +Z, ground at Z ~ 0), then:

1. **Control cage**: Blender voxel remesh, voxel size **0.09** (about 3-4 voxels across a ~0.3-unit column,
   ~1/30 of the slab radius). Result: **12,792 vertices, 12,832 faces, 100% quads**. No decimate needed.
2. **Fit**: Shrinkwrap modifier (NEAREST_SURFACEPOINT, offset 0) targeting the original crop, applied.
   Cage counts unchanged: 12,792 vertices / 12,832 faces, 25,664 edges.
3. **Crease transfer (proximity approximation)**: a cage edge got crease 1.0 (Blender `crease_edge` attribute)
   if its midpoint was within 0.05 of a sharp-edge sample point (mathutils KDTree over 600,000 points).
   Result: **23,824 of 25,664 edges creased = 92.8%**. See "what failed" - this is not a selective transfer.
4. **Subdivision**: Catmull-Clark modifier, level 2 (kept live in the .blend, applied in the GLB export).
   Evaluated subdivided mesh: **205,272 vertices, 410,624 triangles**.
5. Exports: `prop_cage.blend` (on the Mac, 233 MB - it also embeds the 3.8M-vertex original),
   `prop.glb` (24 MB, subdiv applied), `prop_cage.ply` (476 KB), `prop_subdivided.ply` (7.5 MB).

## Step 5: measured fit (Blender python, mathutils KDTree, 150,000 sampled points each way)

Scene units are COLMAP units (uncalibrated; slab radius = 2.75 units for scale):

| direction | mean | median | 95th pct | max | n |
|---|---|---|---|---|---|
| crop points -> subdivided surface (coverage) | 0.0128 | 0.0107 | 0.0294 | 0.1568 | 150,000 |
| subdivided points -> crop surface (overshoot) | 0.0192 | 0.0112 | 0.0691 | 0.2722 | 150,000 |

Mean error is 0.47% of slab radius (crop->fit) and 0.70% (fit->crop). **These numbers flatter the result**:
most sampled crop points lie on the large, near-flat ground/pit sheet inside the cylinder, which any smooth
surface fits well. The renders below are the honest counterweight.

## Renders (Eevee, Blender 5.2 enum `BLENDER_EEVEE`; the 5.3 name `BLENDER_EEVEE_NEXT` does not exist in 5.2)

Same camera, same light, fitted prop tinted blue-grey, original in grey:

- `render_original.png` / `render_fitted.png` - wide pair, camera (8.2, -8.2, 5.2)
- `render_original_zoom.png` / `render_fitted_zoom.png` - close pair, camera (4.6, -4.6, 2.9), 50 mm

What the zoom pair shows, plainly: in the original, the slab rim, the red-formwork ring line, the central core
and the base ring are all readable. In the fitted version the slab has become a rounded blob (rim and formwork
ring gone, core merged into lumpy slab top), the columns survive as thin posts, the base ring partly survives,
and the ground sheet has holes (black patches) where the voxel remesh dropped the rough, thin scan ground.

## What worked

- Locating and cropping a named object from the 19.3M-vertex scene mesh with only numpy: ground-plane RANSAC
  plus camera-ray look-at intersection is a repeatable recipe (numbers above).
- Voxel remesh -> shrinkwrap -> Catmull-Clark runs end to end in seconds in Blender headless (whole script ~6 s
  plus renders), and produces a genuinely quad-only cage (12,832 quads) and a clean subdivided export.
- The columns (worst case for a coarse cage) survived at voxel 0.09.
- Two-way KDTree distance measurement inside Blender python (mathutils) needs no scipy on the Mac.

## What failed or was approximated (specific causes)

1. **Crease projection failed as implemented.** Cause: the source mesh is noisy at triangle scale (29% of all
   edges are >=35 deg), so the "sharp" point cloud covers most of the surface; proximity transfer then creased
   92.8% of cage edges, which preserves nothing in particular. Even so, the slab rim still rounded over in the
   render. Creases must be detected at cage scale on a smoothed normal field, or as fitted feature lines
   (circles for this object class), not from raw face angles.
2. **Voxel remesh cage is not feature-aligned.** It follows volume, not the slab rim or core wall, so
   Catmull-Clark (whose limit surface also pulls inside the cage) melts exactly the hard edges that define a
   hard-surface prop. Distance statistics alone would have called this a pass; the render check caught it.
   Any gate for this subprocess must include a visual/feature check, not only point distances.
3. **Ground contamination.** The cylinder crop includes the ground/pit sheet; the cage wasted most of its
   budget there and the voxel remesh left holes in it. A production subprocess must start from segmentation.
4. **Shrinkwrap offset 0 + Catmull-Clark shrinkage** means the fitted surface sits systematically slightly
   inside the cage on curved parts; visible in the higher fit->crop p95 (0.069) vs crop->fit p95 (0.029).
   Not corrected in this prototype; the draft spec carries a compensation step.
5. Renders are Eevee, not Cycles (faster headless, sufficient for shape comparison; no pixel-score
   verification against held-out photos was attempted in this prototype).

## Draft spec for the prop subprocess (written from what actually worked)

**Inputs**: a segmented object (per-object Gaussian/mesh segment from the splat2world segmentation stage -
not a geometric crop), the scene mesh, COLMAP cameras, and the ground plane.

**Steps**:
1. Localise: ground plane by RANSAC on the scene mesh; object centre from the segment centroid
   (camera-ray look-at intersection as cross-check). Build the prop-local frame (centre at origin, up = +Z).
2. Segment-only crop: keep faces of the object segment plus a 0.1-unit shell; no ground, no neighbours.
3. Feature lines first: smooth face normals over a neighbourhood of ~cage-voxel size, detect sharp edges on
   the smoothed field, cluster them into lines/circles/arcs; these are the crease set. (Replaces raw
   face-angle detection, which measured 29% of all edges as "sharp" and is unusable.)
4. Cage: voxel remesh at voxel size = (smallest feature to keep)/3, 0.09 in this run; require >=95% quads.
5. Fit: shrinkwrap to the segment mesh, then offset the cage outward by the measured mean signed shrinkage
   of a level-2 Catmull-Clark pass, or fit the evaluated surface directly in a second shrinkwrap iteration
   on cage vertices (to be tested; prototype used offset 0 and recorded the bias).
6. Creases: snap cage edges to the fitted feature lines from step 3 and set `crease_edge` = 1.0 only on
   those; a run that creases more than ~25% of cage edges is rejected as a failed detection, not shipped
   (prototype creased 92.8% and would be rejected by this gate).
7. Subdivide Catmull-Clark level 2; export cage (.blend + cage PLY) and subdivided GLB.

**Error gates** (scene units; proposed from this run's measurements, tightened where the prototype was weak):
- coverage (object points -> fitted): mean <= 0.02, p95 <= 0.05, measured on the object segment only
  (prototype, ground included: mean 0.0128, p95 0.0294)
- overshoot (fitted -> object points): mean <= 0.02, p95 <= 0.08 (prototype: mean 0.0192, p95 0.0691)
- crease selectivity: creased cage edges <= 25% of all cage edges (prototype: 92.8% - FAIL)
- feature check: same-camera render pair (original vs fitted) must keep the object's defining edges
  readable to a human reviewer; the prototype FAILS this on the slab rim and core, so by its own draft
  gates this run's prop would **not** ship.
- coverage of the object itself: report what fraction of the object was observed; unobserved sides are
  marked in metadata, never silently invented.

**Fallback rule**: if any gate fails, the subprocess returns the Phase 7 cleaned raw segment mesh for that
object (with the failed scores recorded in metadata) instead of a subdivided prop. The master scene mesh
is never modified by this subprocess.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `tower_crop.ply` - 139 MB, the crop (3,804,371 verts / 7,638,004 faces)
- `prop.glb` - 24 MB, fitted prop with subdivision applied
- `prop_cage.ply` - 476 KB, triangulated cage export; `prop_subdivided.ply` - 7.5 MB
- `render_original.png`, `render_fitted.png`, `render_original_zoom.png`, `render_fitted_zoom.png`
- `fit_stats.json` - all measured numbers from the Blender run
- `sharp_points_local.npy` - 600,000 sharp-edge sample points (prop-local frame)
- `scripts/` - analyze_crop.py, analyze2.py ... analyze10.py, verify_cam.py, crop.py, sharp_edges.py,
  blender_prop_prototype.py, blender_zoom_renders.py
- On the Mac (`<LOCAL_FOLDER>/`): `prop_cage.blend` (233 MB, cage + live Catmull-Clark +
  original crop), all of the above, and run logs `proto.log`, `proto2.log`, `zoom.log` (tmux session `propproto`)
- On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/prop-prototype/`): `tower_crop.ply`, `sharp_points_local.npy`
