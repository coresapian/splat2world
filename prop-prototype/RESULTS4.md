# splat2world prop subprocess prototype, ITERATION 4: RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Iteration 4: finer cage at the feature lines."
Runs BOTH levers named at the end of iteration 3 as two variants, everything else identical to
iteration 3: same feature set (`feature_lines3.json`, 13 circles, completeness PASS carried), same
tower-only target (`tower_only.ply`, 3,516,258 verts), same shrinkwrap, same crease rule (crease only
edges whose both endpoints snapped to the same circle), same cameras, same object-only fit protocol
(150,000 samples each way; this iteration both variants share one fixed target query set, drawn once),
same rim sharpness machinery (radial z_p99 in 0.025 bins, `iter4_sharpness.json`).
Blender 5.2.2 LTS on the Mac, headless, tmux session `propproto` (log `proto_iter4.log`).
Scripts: `scripts/iter4_blender.py`, `scripts/iter4_sharpness.py`. Iterations 1-3 files untouched.

Variant definitions:
- **4A, finer cage throughout**: voxel remesh 0.045 (half of iter2/3's 0.09), snap tolerance 0.045
  in (r, z), crease, Catmull-Clark level 2.
- **4B, snap+crease after a first subdivision**: the iteration 3 cage recipe at 0.09 (voxel remesh +
  shrinkwrap, NO coarse snap/crease), Catmull-Clark level 1 APPLIED so the subdivided mesh becomes
  the cage, snap tolerance 0.045 + crease on that denser mesh, then a second Catmull-Clark level 1
  (effective level 2 total). The shipped "cage" for 4B is therefore the once-subdivided mesh, not the
  coarse cage - see the editable-cage counts below.

**Headline**: 4A is the better variant on almost every measure and is the first prop in four
iterations to pass the overshoot-mean gate, with coverage error halved against iteration 3. But
**neither variant ships**: both still fail the render/feature gate, the slab shoulder still does not
break in either variant (4A trades iter3's declining shoulder for a flat top-height overhang), 4A's
core cliff still lands +0.025 too far out, and 4B additionally fails the slab overshoot-mass gate.
The finer cage bought surface fidelity, not rim position: iteration 3's cliff position error is
unchanged at exactly one profile bin in 4A. The fallback (cleaned raw segment mesh) stands again.

## Step 0: one false start, reported

The first run of `iter4_blender.py` died at the 4A voxel remesh with
`RuntimeError: Operator bpy.ops.object.voxel_remesh.poll() failed, context is incorrect`.
Cause: this script set `target.hide_viewport = True` during scene setup, before cage construction;
iteration 3 only hid the target at render time. A viewport-hidden object cannot be duplicated and
made the active context for voxel_remesh. Fix: hiding moved into `make_cage`/`shoot` (hide_render
only during construction), identical otherwise. The rerun completed both variants in 20.1 s of
Blender wall time. No numbers came from the failed run.

## Step 1: counts at every stage

| stage | iter 3 (reference) | 4A | 4B |
|---|---|---|---|
| voxel remesh | 0.09 -> 10,770 verts / 10,784 faces, 100% quads | 0.045 -> **50,288 verts / 50,726 faces, 100% quads**, remesh 1.9 s | 0.09 -> 10,770 verts / 10,784 faces, 100% quads, remesh 1.3 s |
| after first subdivision applied | n/a | n/a | **43,122 verts / 43,136 faces / 86,272 edges** (this becomes the cage) |
| editable cage a user would actually edit | 10,770 verts / 10,784 faces | **50,288 verts / 50,726 faces** | **43,122 verts / 43,136 faces** (the once-subdivided mesh) |
| snapped vertices (total) | 2,395 (tol 0.09) | 3,361 (tol 0.045) | 3,118 (tol 0.045, on the dense mesh) |
| snapped on slab profile rim (2.800, +0.134) | 63 | **97** | **111** |
| snapped on core profile rim (0.950, +0.773) | 51 | **95** | **12** |
| creased edges | 3,151 / 21,568 = 14.61% | 4,051 / 101,452 = **3.99%** | 4,352 / 86,272 = **5.04%** |
| evaluated subdivided | 172,530 verts / 345,088 tris | **811,178 verts / 1,623,232 tris** | 172,530 verts / 345,088 tris |
| signed bias after (mean / mean abs) | +0.0004 / 0.0124 | +0.0008 / 0.0079 | +0.0001 / 0.0102 |
| Blender wall time (variant, incl. fit + renders) | ~6 s class | 12.9 s | 5.5 s |
| peak process memory (whole Blender process, incl. both 3.5M+ vert imports) | - | 5.74 GB (ru_maxrss, cumulative for the process) | same process figure |

Notes on the snap counts. Halving the tolerance to 0.045 while doubling cage density roughly doubled
the profile rims' coupling in 4A (63 -> 97 slab, 51 -> 95 core): the finer cage puts more vertices
within reach of the exact rim lines. In 4B the slab rim coupled well (111) but the **core rim nearly
missed entirely (12 verts)**: the once-subdivided surface pulls inside the core cliff (Catmull-Clark
shrinkage at the edge), so almost no dense-mesh vertices sit within 0.045 of (0.950, +0.773). 4B's
core crease ring is therefore mostly absent - which matters for reading its cliff numbers below.
Crease percentages fell in both variants not because fewer edges were creased in absolute terms
(4,051 and 4,352 vs iter3's 3,151) but because the denser meshes have 4-5x more edges total.

## Step 2: fit statistics, five surfaces where available

Object-only protocol, 150,000 samples each way, scene units (slab radius 2.75). Iteration 1 was
measured ground-included and is omitted here (see RESULTS3.md); iter2/iter3 rows are from their runs
(same protocol, independently drawn target samples; iter4's two variants share one fixed sample set).

| direction | iter 2 | iter 3 | 4A | 4B |
|---|---|---|---|---|
| coverage (object -> fitted) mean | 0.0178 | 0.0178 | **0.0087** | 0.0159 |
| coverage p95 | 0.0468 | 0.0469 | **0.0221** | 0.0417 |
| coverage median / max | 0.0130 / 0.2142 | 0.0131 / 0.2142 | 0.0066 / 0.0881 | 0.0118 / 0.2345 |
| overshoot (fitted -> object) mean | 0.0220 | 0.0221 | **0.0172** | 0.0197 |
| overshoot p95 | 0.0680 | 0.0680 | **0.0552** | 0.0670 |
| overshoot median / max | 0.0133 / 0.2561 | 0.0134 / 0.2561 | 0.0102 / 0.3003 | 0.0116 / 0.2545 |

4A halves coverage error against iter3 and is the first variant to pass the overshoot-mean gate
(0.0172 <= 0.02). 4B improves modestly on iter3 and also passes overshoot mean, by 0.0003.

## Step 3: rim sharpness, five surfaces (identical machinery, iter4_sharpness.json)

CORE rim (original cliff position 0.9505; plateau = median z_p99 over r [0.80, 0.93]):

| surface | plateau z_p99 | cliff position | position error | transition width | approach error |
|---|---|---|---|---|---|
| original | 0.795 | 0.9505 | - | 0.025 | 0 |
| iter 2 | 0.781 | 0.9505 | 0.000 | 0.025 | 0.0207 |
| iter 3 | 0.777 | 0.9755 | +0.025 | 0.025 | 0.0125 |
| 4A | 0.790 | 0.9755 | **+0.025** | 0.025 | **0.0083** |
| 4B | 0.779 | 0.9505 | **0.000** | 0.025 | 0.0177 |

SLAB rim (original top height 0.128; original overshoot-mass baseline 0.41% is its own rim spread):

| surface | top height median z_p99 r [2.70, 2.80] | height error | overshoot mass % (z >= 0.10, r > 2.83) | shoulder fall radius |
|---|---|---|---|---|
| original | 0.128 | - | 0.41% | > 3.00 (saturated, sparse rim spread) |
| iter 2 | 0.123 | -0.005 | 1.10% | 2.988 |
| iter 3 | 0.126 | -0.002 | 0.77% | 2.988 |
| 4A | 0.125 | -0.003 | **0.64%** | > 3.00 (saturated) |
| 4B | 0.125 | -0.003 | 0.89% | 2.988 |

Reading the slab shoulder honestly. Iteration 3's shoulder DECLINED gradually (z_p99 0.134 at the rim
falling to 0.118 by r 2.963). 4B's shoulder is the same shape (0.134 -> 0.118). **4A's shoulder does
not decline - it does not break either**: its z_p99 stays at 0.128-0.134 all the way out to r 2.988,
i.e. the fitted top surface continues at full top height well past the rim as a flat overhang. Its
low overshoot mass (0.64%) says few vertices live out there, but the vertices that do are at top
height, so the percentile profile never falls and the fall-radius measure saturates (as it does for
the original, for the opposite reason: the original's bins past the rim hold only sparse rim-spread
points, also near top height). So on the slab, 4A exchanged a declining shoulder for a flat
overhang; neither is a break at r 2.80.

Reading the core. 4A holds the plateau best of any fitted surface (0.790 vs original 0.795) and has
the best approach error (0.0083), yet its cliff still lands exactly one bin out (+0.025), identical
to iter3: the creased ring at r 0.950 plus one subdivision shoulder places the evaluated edge one
profile bin beyond the ring, and halving the cage cell did not change that offset. 4B's cliff
position is exact (0.000) - but with only 12 core-rim vertices snapped, its crease ring there is
vestigial, and its approach sags again (0.0177, z_p99 0.752 at r 0.913 vs the original's 0.781):
4B reproduces iteration 2's behaviour at this rim (right position, sagging approach) precisely
because the profile rim barely coupled, just as iter3's +0.025 arrived when the rim DID couple.
Across iterations 2-4 the pattern is consistent: creasing the profile rim buys approach fidelity
at the cost of one bin of cliff position; not creasing it keeps the position and loses the approach.

## Step 4: gate-by-gate verdicts, per variant

Gates as in RESULTS3.md's revised spec (rim gates: cliff position error <= 0.02, approach error
<= 0.02, slab top height error <= 0.005, slab overshoot mass <= 2x the original baseline = 0.82%).

| gate | threshold | 4A | verdict 4A | 4B | verdict 4B |
|---|---|---|---|---|---|
| feature-line completeness (pre-cage) | every expected edge fitted | carried from iter3 | PASS | carried from iter3 | PASS |
| coverage mean | <= 0.02 | 0.0087 | PASS | 0.0159 | PASS |
| coverage p95 | <= 0.05 | 0.0221 | PASS | 0.0417 | PASS |
| overshoot mean | <= 0.02 | 0.0172 | **PASS (first time)** | 0.0197 | PASS (by 0.0003) |
| overshoot p95 | <= 0.08 | 0.0552 | PASS | 0.0670 | PASS |
| creased cage edges | <= 25% | 3.99% | PASS | 5.04% | PASS |
| core cliff position error | <= 0.02 | +0.025 | **FAIL** | 0.000 | PASS |
| core approach error | <= 0.02 | 0.0083 | PASS | 0.0177 | PASS |
| slab top height error | <= 0.005 | -0.003 | PASS | -0.003 | PASS |
| slab overshoot mass | <= 0.82% | 0.64% | PASS | 0.89% | **FAIL** |
| slab shoulder break | shoulder must break at the rim | flat overhang, no break | **FAIL** | declining shoulder, no break | **FAIL** |
| feature/render check | slab rim + core top read as edges | improved, still rounded in profile | **FAIL** | near-identical to iter3 | **FAIL** |

Render judgement (`render_fitted4a_zoom.png`, `render_fitted4b_zoom.png` vs
`render_original2_zoom.png`, identical cameras; wide renders `render_fitted4a.png` /
`render_fitted4b.png` also produced): 4A's slab reads as a flatter, more defined disc than any
previous iteration - the concentric top features and the disc edge are clearer, and the columns and
core read cleanly - but in profile the slab rim still rounds over rather than breaking, and the core
top is still soft. 4B is visually nearly indistinguishable from iteration 3. By the spec's wording
(defining edges must be READABLE as edges to a human reviewer) both fail, 4A by the smallest margin
yet. **Overall: neither prop 4A nor 4B ships under the draft gates.** Fallback stands.

**Which variant is better**: 4A, clearly, on the numbers - coverage halved, best overshoot, best
core approach, best slab overshoot mass, best plateau - and it is also the variant whose remaining
failures are the most specific (one bin of core cliff position; slab shoulder shape). 4B wins
exactly one gate (core cliff position) and does so by barely engaging the core rim at all, while
shipping a 43k-vertex "cage" that defeats the coarse editable cage the subprocess exists to produce.

## Revised spec changes (from iteration 4; [NEW] / [CHANGED] against RESULTS3.md's spec)

- Step 4 (cage) [CHANGED]: the cage-resolution rule the four iterations now support. Surface
  fidelity scales with cell size (0.09 -> 0.045 halved coverage error and brought overshoot mean
  into gate), but rim POSITION error does not: it stayed at +0.025 (one 0.025 profile bin) at both
  resolutions, because it is set by the snap+crease placement (cage ring projected onto the rim plus
  one subdivision shoulder), not by cell size. And no tested resolution BREAKS a shoulder: the
  scan's own rim transition width here is 0.025 (one bin), while the finest cage tested is 0.045,
  still ~2x the rim width. Rule: **size the cage cell to the sharpest rim the prop must express -
  cell <= the rim's measured transition width (profile cliff width), not a fixed fraction of the
  object**. For this object that means voxel <= ~0.025, roughly 16x iteration 3's cage - untested,
  and recorded as the next lever if this line is pursued, ahead of any gate loosening. Until a cage
  at that resolution is tested, hard rims whose scan transition is narrower than the cage cell
  should be EXPECTED to fail the render gate, and the completeness gate should say so up front.
- Step 6 (creases) [NEW]: expect a crease ring placed exactly on a rim to push the evaluated edge
  outward by about half a cage cell / one profile bin (observed +0.025 at both 0.09 and 0.045
  cells). A placement correction - snapping the ring one half-cell INSIDE the measured rim - is the
  obvious candidate fix; recorded, not tried in this iteration (both variants placed rings exactly
  on the measured rims, as specified).
- Route decision [NEW]: the two-pass route (subdivide, then snap+crease, then subdivide again) is
  **NOT the recommended production route**. Three measured reasons: (1) its shipped cage is the
  once-subdivided mesh (43,122 verts here vs the 10,770-vert coarse cage), giving up the coarse
  editable cage that is the point of a SubD prop; (2) its snap coupling collapses exactly where it
  is needed most - the subdivided surface shrinks inside sharp rims, so at the core rim only 12 of
  43,122 vertices fell within tolerance (vs 95 for the finer-cage route at the same tolerance);
  (3) it was dominated by the finer-cage route on coverage, overshoot, approach error, and slab
  overshoot mass, winning only cliff position, and that by non-engagement. **The recommended
  production route is 4A's: a single cage at a resolution sized to the sharpest rim, snap+crease
  once at cage scale.**
- Error gates [CHANGED]: add the slab shoulder-break check as an explicit measured gate, not only
  a render impression: report z_p99 across the rim bins for original and fitted; a fitted shoulder
  that either declines gradually over > 4 bins past the rim (iter2/3, 4B) or holds top height for
  > 4 bins past the rim (4A's overhang) fails. The shoulder fall-radius measure alone cannot carry
  this gate - it saturates for sparse-bin reasons on both the original and on 4A.

## Honest limits

1. 4A's core cliff position error (+0.025) is at the resolution limit of the sharpness machinery
   itself (0.025 bins): the measure cannot distinguish +0.013 from +0.025. The gate (<= 0.02) sits
   below the bin width, so this verdict is "one bin out, as measured" - finer profile bins would be
   needed to grade it more precisely, and were not introduced, to keep the five-surface comparison
   on identical machinery.
2. The render gate remains a human judgement at two fixed cameras; 4A is the closest call of the
   four iterations. A different reviewer could pass 4A's wide shot; the zoom profile is where it
   fails, and the slab profile numbers (no break, flat overhang) back the fail independently of
   taste.
3. 4B's design conflates two changes by construction (denser snap target AND a second subdivision
   from a denser cage); its final evaluated count equals iter2/3 (172,530) while 4A's is 811,178,
   so 4B-vs-4A fit comparisons cross different evaluated resolutions as well as different routes.
   That asymmetry is inherent to the two levers as specified and is stated, not hidden.
4. Both variants' crease percentages (3.99% / 5.04%) are not comparable to iter2/3's (13.88% /
   14.61%) as selectivity measures: the denominators grew 4-5x with mesh density while absolute
   creased counts stayed in the same range (3.1-4.4k). The <= 25% gate passes trivially at these
   densities; the informative numbers are the per-rim snap counts.
5. Peak memory (5.74 GB) is the whole Blender process including the 3.8M-vert crop and 3.5M-vert
   target imports, cumulative across both variants in one process; it is not a per-variant figure.
   The 0.045 voxel remesh itself was not the bottleneck (1.9 s); no fallback voxel size was needed.
6. Everything from iterations 1-3 still applies: geometric mask instead of segmentation; snap
   tolerance is hard and creased-loop closure still not measured; Eevee renders; no held-out photo
   pixel verification; uncalibrated COLMAP units; the formwork ring is present-but-unidentified.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS4.md` - this file
- `fit_stats4.json` - Blender-side numbers for both variants (cage stages, snap per circle, crease,
  bias, fit stats, runtimes)
- `iter4_sharpness.json` - z_p99 profiles and rim measures for original / iter2 / iter3 / 4A / 4B
- `prop4a_cage.ply` - 1.9 MB (the 0.045 cage, triangulated export); `prop4a_subdivided.ply` - 30 MB
- `prop4b_cage.ply` - 1.6 MB (the once-subdivided dense cage, post snap+crease, triangulated export);
  `prop4b_subdivided.ply` - 6.3 MB
- `render_fitted4a.png`, `render_fitted4a_zoom.png`, `render_fitted4b.png`,
  `render_fitted4b_zoom.png` (Eevee; cameras identical to iterations 1-3)
- `scripts/iter4_blender.py`, `scripts/iter4_sharpness.py`
- On the Mac (`~/splat2world-prop-prototype/`, tmux session `propproto`): `prop4a_cage.blend`
  (449 MB) and `prop4b_cage.blend` (448 MB) - each embeds the full crop and the tower-only mesh,
  which is why they stay on the Mac - plus `proto_iter4.log` and copies of the outputs above
