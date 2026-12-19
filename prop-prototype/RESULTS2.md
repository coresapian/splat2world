# splat2world prop subprocess prototype, ITERATION 2: RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Iteration 2: feature lines first, then cage and creases."
Implements the draft spec from iteration 1 (RESULTS.md, steps 3-6 and its error gates) on the same object:
the circular concrete tower cropped from the GPU workstation smoke mesh (`tower_crop.ply`, 3,804,371 verts /
7,638,004 faces, prop-local frame: tower centre at origin, up = +Z, ground at Z ~ 0).
Blender 5.2.2 LTS on the Mac, headless, tmux session `propproto`. Iteration 1 files untouched.
New scripts: `scripts/iter2_features.py`, `scripts/iter2_cluster.py`, `scripts/iter2_cluster_b.py`,
`scripts/iter2_mask.py` (the GPU workstation, numpy/scipy), `scripts/iter2_blender.py` (Mac).

**Headline**: crease selectivity is fixed (13.9% of cage edges creased, gate <=25%, vs 92.8% in iteration 1)
and object-only fit gates mostly pass, but the render/feature gate still fails: the slab top rim was never
detected as a feature line, so the top edge still rounds over. By the draft gates, prop 2 would still NOT
ship; the fallback (cleaned raw segment mesh) still applies. The shrinkage-compensation step turned out to
be a no-op: the measured signed bias is ~0, so iteration 1's "systematic inward bias" hypothesis is not
supported (see step 4).

## Step 1: feature lines first (the GPU workstation, iter2_features.py + iter2_cluster*.py)

**Smoothed normal field, exact method.** Face normals (area-weighted) were averaged to vertex normals, then
smoothed by 25 iterations of row-normalised mesh-adjacency averaging (each iteration replaces a vertex normal
with the normalised average of its own and its edge-neighbours' normals; scipy CSR, 11,459,638 unique edges).
Why 25: the crop's mean triangle edge length is only **0.0050 units**, so the iteration-1 target of a
0.09-unit neighbourhood would need ~318 random-walk steps ((0.09/0.005)^2); k was capped at 25, i.e. a
25-ring graph neighbourhood (~0.125 units of path length, ~0.025 units RMS displacement). That proved more
than enough to kill triangle-scale noise (below). Per-face smoothed normals = normalised mean of the three
smoothed vertex normals; edge angle = angle between the smoothed normals of the two faces sharing an edge.

**Effect of smoothing on sharp-edge counts** (11,454,374 interior edges):

| threshold | raw face angles (iter 1 method) | smoothed field (iter 2) |
|---|---|---|
| >= 20 deg | 46.4% of edges | 0.178% (20,341 edges) |
| >= 35 deg | 28.5% (iter 1: 29%) | 0.018% (2,103 edges) |
| >= 15 deg | - | 0.514% (58,858 edges) |

Detection threshold chosen by rule (smallest of 15/20/25/30 deg whose count is <= 400k): **15 deg**,
58,858 sharp edges (0.51%), midpoints saved as the sharp point set.

**Clustering into circles.** Sharp midpoints were clustered in (height z, radius r) histogram space
(axis = local Z through the tower centre, so a horizontal circle is a point in (r, z)). Two passes:
variant A (0.05 bins, peak >= 300/bin, component >= 800 points, refine tol 0.08) gave 6 circles;
variant B (0.03 bins, peak >= 100/bin, component >= 400 points, refine tol 0.06, two extra refine rounds)
gave 12 and superseded A (finer bins separate rings that A merged). Variant B fitted circles, sorted by
supporting sharp-point count (residual = distance in (r, z) space from the fitted (radius, height)):

| # | radius | height z | points | resid median | resid p90 | likely identity |
|---|---|---|---|---|---|---|
| 1 | 1.046 | +0.045 | 3,123 | 0.028 | 0.058 | unidentified concentric slab feature (strongest line in the scan) |
| 2 | 0.497 | +0.869 | 2,747 | 0.036 | 0.057 | core top inner rim (the hollow core's opening) |
| 3 | 1.796 | -0.058 | 2,585 | 0.039 | 0.057 | unidentified concentric slab joint |
| 4 | 2.141 | -0.346 | 1,298 | 0.040 | 0.054 | base ring top edge |
| 5 | 2.742 | -0.021 | 1,036 | 0.024 | 0.045 | **slab rim** (radius matches the 2.75 slab) |
| 6 | 2.291 | -0.327 | 933 | 0.033 | 0.052 | base ring top edge, second radius |
| 7 | 2.972 | -0.040 | 911 | 0.033 | 0.058 | crop-rim / ground contact ring (outside the slab; snapped 0 cage verts) |
| 8 | 2.278 | -0.024 | 862 | 0.026 | 0.041 | concentric slab feature near site level |
| 9 | 2.608 | -0.045 | 814 | 0.030 | 0.052 | slab underside / contact ring |
| 10 | 0.662 | +0.842 | 641 | 0.012 | 0.024 | core top outer rim (tightest fit of all) |
| 11 | 1.449 | -0.134 | 604 | 0.029 | 0.048 | unidentified concentric feature |
| 12 | 1.313 | +0.085 | 476 | 0.013 | 0.041 | unidentified; below the 600-point use threshold, not used for snap/crease |

**What was NOT found**: no circle at the slab top rim (expected r ~ 2.75, z ~ +0.2) and none at the core
outer wall top (r ~ 0.85, z ~ +1.05). In the smoothed field those two edges do not form a (r, z) density
peak at the 100-points-per-bin level: the scan itself rounds them (slab top surface points spread over
H 0.05..0.35 in iteration 1's profile), so there is no sharp line to detect at cage scale either. This is
the direct cause of the render-gate failure in step 5.
**Vertical lines**: a dedicated leftover-point check (azimuth/radius cells with z-span > 0.6) found one
weak candidate (theta 233 deg, r 0.573, 288 points, z -0.13..+0.90, on the core wall) - consistent with a
formwork seam on the core, not a structural edge. No column edges, as expected for round columns. No
vertical line was used.

## Step 2: object-only mask (the GPU workstation, iter2_mask.py)

A first mask based on near-horizontal smoothed normals (|nz| > 0.93 in height bands) removed only 47,540
faces: the crop's site-level surface is rough dirt/concrete (median |nz| ~ 0.78 in the z ~ 0 band), not a
clean plane, and the crop contains **no points below z = -0.95** (the pit floor was never reconstructed
inside the crop radius). The working mask is therefore radial/height based, using iteration 1's measured
profile. A vertex is an object point if any of:

- r <= 2.80 and z >= -0.55 (slab, core, formwork, upper base ring), or
- 1.90 <= r <= 2.90 and -0.95 <= z < -0.55 (columns / lower base ring band), or
- r > 2.80 and z >= +0.12 (slab rim outer spread above site level).

Result: **3,510,044 object vertices, 294,327 non-object vertices** (294,132 of them the ground annulus
r > 2.80, z < 0.12). Faces with all 3 vertices non-object removed: **579,185 faces removed, 7,058,819
kept**. Tower-only mesh: `tower_only.ply` (world frame, 3,516,258 verts including boundary-face verts,
133,959,977 bytes; copy in this folder as `tower_only2.ply`, original on the GPU workstation under
`splat2world-run/prop-prototype/iter2/`). Stated limit: dirt at site level *inside* r = 2.80 that is not
covered by the slab cannot be separated from the slab underside by geometry alone; only the segmentation
stage removes that class. The cage and all "object-only" measurements below use this tower-only mesh.

## Step 3: cage with feature alignment (Mac, iter2_blender.py, route (a))

Route (a) as specified: voxel remesh of the **tower-only** mesh at 0.09 -> cage **10,770 verts / 10,784
faces, 100% quads** (iteration 1: 12,792 / 12,832 from the full crop; the difference is the removed ground
annulus budget). Shrinkwrap (NEAREST_SURFACEPOINT, offset 0) to the tower-only mesh. Then **snap**: any
cage vertex within 0.09 (the voxel size) in (r, z) distance of a fitted circle (the 11 circles with
>= 600 points and residual median <= 0.04; circle 12 excluded) was projected exactly onto that circle
(radius and height set, azimuth preserved): **2,281 of 10,770 cage vertices snapped**. Per circle
(n-descending order of the table above): 313, 75, 366, 97, 362, 128, 0, 363, 358, 113, 106 - the r = 2.972
ground-contact circle snapped 0, as expected, since the cage no longer reaches it.
**Creases**: `crease_edge` = 1.0 only on cage edges whose **both** endpoints snapped to the **same** circle:
**2,993 of 21,568 cage edges = 13.88%** (iteration 1: 23,824 of 25,664 = 92.8%).
Catmull-Clark level 2 evaluated: **172,530 verts, 345,088 triangles**.

## Step 4: shrinkage compensation - measured, and a no-op

Signed bias of the evaluated level-2 surface against the tower-only target (60,000 sampled evaluated
points; sign from the nearest target vertex's normal; negative = fitted surface inside the target):

- BEFORE compensation: mean signed **+0.0002**, mean absolute 0.0096.
- Compensation applied as specified (cage vertices offset along their normals by -bias): **-0.0002**,
  i.e. nothing.
- AFTER compensation + snap: mean signed **+0.0002**, mean absolute 0.0123 (snap slightly *raised* mean
  absolute distance: it trades a little surface accuracy for edge alignment).

Conclusion: with a shrinkwrap-fitted cage there is **no systematic signed shrinkage bias** to compensate
at level 2; positive and negative deviations cancel. Iteration 1's fit->crop p95 asymmetry (0.069 vs
0.029) is a tail effect (overshoot excursions at features and holes), not a global inward offset. The
compensation step is therefore removed from the draft spec as a mandatory step and replaced by a
measurement-only check (below).

## Step 5: gates (iteration 1 draft gates, object-only point set unless stated)

Fit statistics, 150,000 samples each way, mathutils KDTree, scene units (slab radius = 2.75):

| direction | mean | median | p95 | max |
|---|---|---|---|---|
| object (tower-only) -> fitted (coverage) | 0.0178 | 0.0130 | 0.0468 | 0.2142 |
| fitted -> object (overshoot) | 0.0220 | 0.0133 | 0.0680 | 0.2561 |
| full crop -> fitted (ground included, iter-1 protocol) | 0.0309 | 0.0138 | 0.1469 | 0.4520 |
| fitted -> full crop (ground included) | 0.0217 | 0.0134 | 0.0650 | 0.2831 |

The ground-included coverage is *worse* than iteration 1 (0.0128 / 0.0294) by design: the fitted prop no
longer models the ground annulus at all, so crop points there have nothing to match. This is why the gates
must be judged on the object-only set, as the draft spec already said.

| gate | threshold | iteration 1 | iteration 2 | verdict |
|---|---|---|---|---|
| coverage mean (object) | <= 0.02 | 0.0128 (ground incl.) | 0.0178 | PASS |
| coverage p95 (object) | <= 0.05 | 0.0294 (ground incl.) | 0.0468 | PASS |
| overshoot mean (object) | <= 0.02 | 0.0192 (ground incl.) | 0.0220 | **FAIL** (marginal, +10%) |
| overshoot p95 (object) | <= 0.08 | 0.0691 (ground incl.) | 0.0680 | PASS |
| creased cage edges | <= 25% | 92.8% | **13.88%** | PASS |
| feature/render check | slab rim, formwork ring, core top readable | FAIL | FAIL (improved) | **FAIL** |

Render judgement (`render_fitted2_zoom.png` vs `render_original2_zoom.png`, same cameras as iteration 1;
iteration 1's `render_fitted_zoom.png` is the third side of the comparison): compared with iteration 1 the
slab now reads as a flat disc with a concentric step on top (the formwork-ring area) and the core is a
distinct raised cylinder instead of merging into a lumpy slab top; columns and base ring read as before.
But the slab **top rim still rounds over in profile** - the one circle fitted at the rim is at z = -0.021
(slab mid/underside height), and no top-rim circle existed to snap or crease (step 1). The core top rim is
creased (circles 2 and 10) yet still reads soft at this cage resolution. The remaining sheet holes visible
around the base are in the tower-only target itself (thin pit-side surfaces the voxel remesh drops), as in
iteration 1.
**Overall: prop 2 would NOT ship under the draft gates** (overshoot mean marginal fail + feature gate
fail). Fallback stands: return the cleaned raw segment mesh with these scores recorded.

## Honest limits

1. Feature detection is limited by the scan, not only by the detector: the slab top rim and core outer top
   are rounded *in the scan data* at cage scale, so no (r, z) density peak exists there. Smoothing at a
   larger scale might merge them into detectable lines, at the cost of also merging the close ring pairs
   (z = -0.02..-0.05 cluster).
2. 5 of the 11 used circles are unidentified concentric slab features. Snapping to them is geometrically
   local and harmless in this run (each snapped 75-366 verts), but an unidentified line is not the same as
   a known structural edge; a production run should label or reject unidentified lines.
3. The mask is a geometric stand-in for segmentation, with the contamination class stated in step 2.
   Object-only numbers are therefore "tower-only by radial/height rule", not segment truth.
4. Snap uses a hard 0.09 tolerance in (r, z); cage vertices just outside it stay unaligned, so creased
   loops are not guaranteed closed. Loop closure was not measured.
5. Overshoot mean got slightly worse than iteration 1's ground-included number (0.0220 vs 0.0192) while
   coverage on the harder object-only set stayed in gate: the snap step and the smaller cage (10,784 vs
   12,832 faces for a similar area) trade surface fidelity for edge alignment.
6. Renders are Eevee, not Cycles; no held-out photo pixel verification was attempted (unchanged from
   iteration 1).
7. Bias measurement uses target *vertex* normals from the PLY import (face-averaged), adequate for a
   mean-signed estimate, not for per-point signed distance truth.

## Draft spec, revised (changes from iteration 1 marked [CHANGED] / [NEW] / [REMOVED])

**Inputs**: a segmented object (per-object Gaussian/mesh segment from the splat2world segmentation
stage - not a geometric crop), the scene mesh, COLMAP cameras, and the ground plane.

**Steps**:
1. Localise: ground plane by RANSAC on the scene mesh; object centre from the segment centroid
   (camera-ray look-at intersection as cross-check). Build the prop-local frame (centre at origin, up = +Z).
2. Segment-only crop: keep faces of the object segment plus a 0.1-unit shell; no ground, no neighbours.
   [CHANGED] Until the segmentation stage exists, a radial/height mask from the object's measured profile
   is an acceptable stand-in (iteration 2: 579,185 of 7,638,004 faces removed), provided the mask rule and
   its known contamination class are recorded in metadata.
3. Feature lines first: smooth vertex normals by mesh-adjacency averaging (iteration 2: 25 iterations of
   row-normalised neighbour averaging; [CHANGED] the neighbourhood must be stated in graph rings and in
   units via the measured mean edge length - a fixed "0.09-unit radius" is meaningless when triangle edges
   are 0.005 units), detect sharp edges on the smoothed field (iteration 2: 15 deg gave 0.51% of edges,
   vs 29% raw at 35 deg), cluster them into lines/circles/arcs in a suitable parameter space ((r, z)
   histogram clustering for axis-aligned circular features; iteration 2 variant B settings: 0.03 bins,
   peak >= 100/bin, component >= 400 points, refine tol 0.06). [NEW] Report every fitted line with support
   count and (r, z) residual, and explicitly list expected-but-not-found lines: a missing line at a known
   hard edge (iteration 2: slab top rim, core outer top) predicts a render-gate failure before any cage
   work is done.
4. Cage: voxel remesh at voxel size = (smallest feature to keep)/3, 0.09 in both runs; require >=95%
   quads (both runs: 100%).
5. Fit: shrinkwrap to the segment mesh. [REMOVED] Mandatory outward-offset shrinkage compensation:
   measured signed bias was +0.0002 before and after (a no-op). [CHANGED] Replaced by a measurement-only
   check: report mean signed bias of the evaluated surface; investigate only if |mean signed| > 0.005.
6. Creases: [CHANGED] snap cage vertices within one voxel size in parameter space onto the fitted feature
   lines (iteration 2: 2,281 of 10,770 verts), then set `crease_edge` = 1.0 only on edges whose both
   endpoints snapped to the same line (iteration 2: 13.88% of cage edges). Lines with < 600 supporting
   points or residual median > 0.04 are not used. A run that creases more than ~25% of cage edges is
   rejected as a failed detection, not shipped (iteration 1: 92.8% - FAIL; iteration 2: 13.88% - PASS).
7. Subdivide Catmull-Clark level 2; export cage (.blend + cage PLY) and subdivided GLB.

**Error gates** (scene units; measured on the object segment only):
- coverage (object points -> fitted): mean <= 0.02, p95 <= 0.05 (iteration 2: 0.0178 / 0.0468 - PASS)
- overshoot (fitted -> object points): mean <= 0.02, p95 <= 0.08 (iteration 2: 0.0220 / 0.0680 -
  mean FAIL by 0.002; [CHANGED] keep the threshold: it correctly flags that snapping costs surface
  fidelity, and the margin is small enough that a finer cage is the named fix, not a looser gate)
- crease selectivity: creased cage edges <= 25% of all cage edges (iteration 2: 13.88% - PASS)
- [NEW] feature-line completeness: every hard edge named in the object's feature list must have a fitted
  line before cage work starts; a missing line is recorded and the prop is expected to fail the feature
  check (iteration 2 would have been flagged here, before the Blender run)
- feature check: same-camera render pair (original vs fitted) must keep the object's defining edges
  readable to a human reviewer (iteration 2: FAIL - slab top rim still rounded; formwork step and core
  improved over iteration 1)
- coverage of the object itself: report what fraction of the object was observed; unobserved sides are
  marked in metadata, never silently invented.

**Fallback rule** (unchanged): if any gate fails, the subprocess returns the Phase 7 cleaned raw segment
mesh for that object (with the failed scores recorded in metadata) instead of a subdivided prop. The
master scene mesh is never modified by this subprocess. Iteration 2's prop hits this fallback.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS2.md` - this file
- `feature_lines2.json` - threshold choice, variant A (6) and variant B (12) circle tables, vertical-line candidate
- `fit_stats2.json` - all Blender-side numbers (cage, snap, crease, bias, fit stats)
- `tower_only2.ply` - 128 MB, the tower-only target mesh (same content as the GPU workstation/Mac `tower_only.ply`)
- `prop2_cage.ply` - 401 KB; `prop2_subdivided.ply` - 6.3 MB; `prop2.glb` - 20 MB
- `render_original2.png`, `render_fitted2.png`, `render_original2_zoom.png`, `render_fitted2_zoom.png`
  (Eevee; wide camera (8.2, -8.2, 5.2), zoom (4.6, -4.6, 2.9) 50 mm - identical to iteration 1, whose
  `render_fitted_zoom.png` completes the three-way comparison)
- `scripts/iter2_features.py`, `scripts/iter2_cluster.py`, `scripts/iter2_cluster_b.py`,
  `scripts/iter2_mask.py`, `scripts/iter2_blender.py`
- On the Mac (`<LOCAL_FOLDER>/`, tmux session `propproto`): `prop2_cage.blend` (447 MB -
  embeds the full crop and the tower-only mesh, which is why it stays on the Mac), `proto_iter2.log`,
  plus all files above
- On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/prop-prototype/iter2/`): smoothed normals, local-frame
  vertices, interior edges and angles, sharp points, masks, `tower_only.ply`, `feature_lines2.json`,
  `iter2_feature_stats.json`, `iter2_mask_stats.json`
