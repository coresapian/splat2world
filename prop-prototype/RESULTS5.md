# splat2world prop subprocess prototype, ITERATION 5: RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Iteration 5: 0.025 cage plus crease rings
placed half a cell inside."
Exactly two changes from iteration 4A (the winning variant of iteration 4), everything else
identical: same feature set (`feature_lines3.json`, 13 circles, completeness PASS carried), same
tower-only target (`tower_only.ply`, 3,516,258 verts), same shrinkwrap and bias-compensation
protocol, same crease rule (crease only edges whose both endpoints snapped to the same circle),
same Catmull-Clark level 2, same object-only fit protocol (150,000 samples each way, full sample
count kept - no reduction was needed), same rim sharpness machinery (radial z_p99 in 0.025 bins,
`iter5_sharpness.json`), same cameras. Blender 5.2.2 LTS on the Mac, headless, tmux session
`propproto` (log `proto_iter5.log`, exit 0). Scripts: `scripts/iter5_blender.py`,
`scripts/iter5_sharpness.py`. Iterations 1-4 files untouched.

The two changes:
1. **Voxel size 0.025** (4A: 0.045), snap tolerance 0.025 in (r, z). This tests RESULTS4's spec
   rule: cage cell <= the rim's measured transition width (here 0.025, one profile bin).
2. **Crease ring placement offset**: each circle's snap TARGET radius is the fitted radius plus a
   per-circle offset of half a cell (0.0125), directed INSIDE the rim - toward the surface the
   rim bounds. Assignment (which vertices snap to which circle) is still measured against the
   TRUE circle; only the projection target moves. Circle heights are never offset. This tests
   RESULTS4's recorded candidate fix for the +0.025 outward push of the evaluated cliff edge.

**Headline**: the ring-placement fix works exactly as predicted, and the resolution rule does
not deliver what it promised. The core cliff position error goes from +0.025 to **0.000** - the
first time a variant passes that gate WITH the profile rim actually engaged (134 snapped verts,
best-ever approach error) rather than by barely engaging it (iterations 2 and 4B). But the slab
shoulder still does not break at a 0.025 cell: the fitted top surface holds full top height for
10 profile bins past the rim, the same flat-overhang shape as 4A. **Prop 5 does NOT ship**: it
fails the slab shoulder-break gate and the render/feature gate, while passing the other ten
gates - the most of any iteration. The fallback (cleaned raw segment mesh) stands.

## The three questions, answered plainly

**(a) Did the 0.025 cell make the slab shoulder break? NO.** The slab z_p99 profile past the rim
(r 2.813-2.988) is 0.133, 0.135, 0.133, 0.129, 0.129, 0.132, 0.133, 0.129 - flat at top height,
never below the 0.114 fall threshold; the shoulder fall radius saturates (> 3.00) and 10 bins sit
at top height past the rim, one MORE than 4A's 9. Halving the cell from 0.045 to 0.025 changed
the shoulder's shape not at all. The overhang is not a resolution defect.

**(b) Did the half-cell-inside placement fix the core cliff position? YES, exactly.** Cliff
position error: iter3 +0.025, 4A +0.025, iter5 **0.000** - the evaluated cliff falls in the same
profile bin as the original (z_p99 0.773 at r 0.938, 0.091 at r 0.963; original 0.773 / 0.095).
It did not overshoot inward (an inward overshoot of one bin would read -0.025) and it did not
disengage: core-rim snap coupling ROSE from 95 (4A) to 134 verts, the plateau is the best of any
fitted surface (0.792 vs original 0.795), and the approach error improved to **0.0050**, the best
of all five surfaces (iter2 0.0207, iter3 0.0125, 4A 0.0083). Placement, not resolution, was the
cause of the position error, and half a cell inside is the right correction at this cell size.

**(c) Does prop 5 ship under the gates? NO.** Gate by gate in Step 5: 10 of 12 pass, including
every fit gate and, for the first time with the rim engaged, the core cliff position gate. The
two failures are the slab shoulder-break gate and the render/feature gate. Fallback stands.

## Step 1: feasibility of the 0.025 cage (the price of the resolution rule)

| measure | iter 3 (0.09) | 4A (0.045) | iter 5 (0.025) |
|---|---|---|---|
| voxel remesh time | ~1.3 s class | 1.9 s | 2.0 s |
| editable cage verts / faces | 10,770 / 10,784 | 50,288 / 50,726 | **183,122 / 185,326** |
| cage quad fraction | 100% | 100% | 100% |
| cage edges | 21,568 | 101,452 | 370,652 |
| evaluated (CC L2) verts / tris | 172,530 / 345,088 | 811,178 / 1,623,232 | **2,963,012 / 5,930,432** |
| variant wall time (build + fit + renders) | ~6 s class | 12.9 s | 37.6 s |
| peak process memory | - | 5.74 GB (whole process, both iter4 variants) | **10.26 GB** (whole process, this variant only, incl. both 3.5M+ vert imports) |
| subdivided PLY size | 6.3 MB | 30.8 MB | 112.7 MB |

The 0.025 remesh was fully feasible - no fallback voxel size, no sample reduction (150,000 each
way, as specified). The scaling is the honest cost: cage verts x3.64 vs 4A (x17.0 vs iter3),
evaluated verts x3.65, runtime x2.9, memory roughly x1.8 against iter4's two-variant process
figure. And the cage a user would actually edit is now **183,122 vertices** - see the spec
revision for what that does to the "coarse editable cage" premise.

## Step 2: per-circle ring placement offsets

Offset = displacement of the snap-target radius from the fitted radius; "inside" = toward the
surface the rim bounds. Applied only where that side is geometrically well-defined.

| idx | radius | z | identity / source | offset | reason |
|---|---|---|---|---|---|
| 0 | 1.046 | +0.045 | unidentified concentric feature (smoothed) | 0 | unidentified; bounded side unknown |
| 1 | 0.497 | +0.869 | core top INNER rim (smoothed) | **+0.0125** | inner rim: bounded core-top surface lies at LARGER r, so inside = +r |
| 2 | 1.796 | -0.058 | unidentified slab joint (smoothed) | 0 | unidentified; bounded side unknown |
| 3 | 2.141 | -0.346 | base ring top edge, INNER edge of top annulus (smoothed) | **+0.0125** | bounded annulus surface lies at larger r |
| 4 | 2.742 | -0.021 | slab rim mid-height line, on the vertical rim wall (smoothed) | **-0.0125** | same physical edge as idx 11; slab body lies at smaller r |
| 5 | 2.291 | -0.327 | base ring top edge, OUTER edge (smoothed) | **-0.0125** | bounded annulus surface lies at smaller r |
| 6 | 2.972 | -0.040 | ground-contact ring (smoothed) | 0 | not a rim of the prop's own surface; snapped 0 verts in every iteration |
| 7 | 2.278 | -0.024 | unidentified slab feature (smoothed) | 0 | unidentified; bounded side unknown |
| 8 | 2.608 | -0.045 | slab underside ring, outer edge of underside surface (smoothed) | **-0.0125** | bounded underside surface lies at smaller r |
| 9 | 0.662 | +0.842 | line ON the sloping core top (smoothed) | 0 | a contour on a continuous surface, not an edge; no bounded side - offsetting it would shift the surface, not an edge |
| 10 | 1.449 | -0.134 | unidentified (smoothed) | 0 | unidentified; bounded side unknown |
| 11 | 2.800 | +0.134 | **slab top rim (profile)** | **-0.0125** | outer rim; slab top surface lies at smaller r. Snap target r = 2.7875 |
| 12 | 0.950 | +0.773 | **core top outer rim (profile)** | **-0.0125** | outer rim; core top surface lies at smaller r. Snap target r = 0.9375 |

Only idx 12's effect is independently gated (core cliff position); idx 11's is partly visible in
the slab measures. The inner-rim offsets (idx 1, 3, +r direction) have NO gate measuring their
rims' positions - their correctness is argued geometrically, not measured. Recorded as a limit.

## Step 3: snap and crease

Snap tolerance 0.025 (halved from 4A's 0.045, scaling with the cell), assignment to the nearest
TRUE circle, projection onto the offset snap radius. Despite the halved tolerance, total snapped
verts ROSE (3,805 vs 4A's 3,361) because cage density rose x3.6.

| circle idx | iter 3 (tol 0.09) | 4A (tol 0.045) | iter 5 (tol 0.025) |
|---|---|---|---|
| 0 | 313 | 443 | 353 |
| 1 | 75 | 185 | 236 |
| 2 | 366 | 444 | 539 |
| 3 | 97 | 126 | 164 |
| 4 | 362 | 426 | 371 |
| 5 | 128 | 206 | 242 |
| 6 | 0 | 0 | 0 |
| 7 | 363 | 609 | 884 |
| 8 | 358 | 368 | 406 |
| 9 | 113 | 205 | 205 |
| 10 | 106 | 157 | 149 |
| 11 slab profile rim | 63 | 97 | **122** |
| 12 core profile rim | 51 | 95 | **134** |
| **total snapped** | 2,395 | 3,361 | **3,805** |
| creased edges | 3,151 / 21,568 = 14.61% | 4,051 / 101,452 = 3.99% | **4,343 / 370,652 = 1.17%** |

Signed bias: before compensation +0.0013 signed / 0.0063 mean abs (compensation -0.0013 applied,
same protocol as iters 3-4); after the full build +0.0013 / 0.0064 - the compensation remains a
no-op in effect, as in every iteration since it was introduced. The measurement-only conclusion
of iteration 2 stands.

## Step 4: fit statistics, all iterations

Object-only protocol, 150,000 samples each way, scene units (slab radius 2.75). Iteration 1 was
measured ground-included (flattered it) and is marked *; iters 2-5 share the object-only protocol.

| direction | iter 1* | iter 2 | iter 3 | 4A | iter 5 |
|---|---|---|---|---|---|
| coverage (object -> fitted) mean | 0.0128* | 0.0178 | 0.0178 | 0.0087 | **0.0053** |
| coverage p95 | 0.0294* | 0.0468 | 0.0469 | 0.0221 | **0.0137** |
| coverage median / max | - | 0.0130 / 0.2142 | 0.0131 / 0.2142 | 0.0066 / 0.0881 | 0.0040 / 0.0692 |
| overshoot (fitted -> object) mean | 0.0192* | 0.0220 | 0.0221 | 0.0172 | **0.0162** |
| overshoot p95 | 0.0691* | 0.0680 | 0.0680 | 0.0552 | 0.0555 |
| overshoot median / max | - | 0.0133 / 0.2561 | 0.0134 / 0.2561 | 0.0102 / 0.3003 | 0.0090 / 0.3176 |

Surface fidelity kept scaling with resolution: coverage mean fell by another 39% from 4A
(0.0087 -> 0.0053) and coverage p95 by 38%; overshoot mean improved slightly (0.0172 -> 0.0162);
overshoot p95 is unchanged (0.0555 vs 0.0552). All fit gates pass, with the widest margins yet.

## Step 5: rim sharpness, five surfaces (identical machinery, iter5_sharpness.json)

CORE rim (original cliff position 0.9505; plateau = median z_p99 over r [0.80, 0.93]):

| surface | plateau z_p99 | cliff position | position error | transition width | approach error |
|---|---|---|---|---|---|
| original | 0.795 | 0.9505 | - | 0.025 | 0 |
| iter 2 | 0.781 | 0.9505 | 0.000 | 0.025 | 0.0207 |
| iter 3 | 0.777 | 0.9755 | +0.025 | 0.025 | 0.0125 |
| 4A | 0.790 | 0.9755 | +0.025 | 0.025 | 0.0083 |
| **iter 5** | **0.792** | **0.9505** | **0.000** | 0.025 | **0.0050** |

Iter5's core profile, bin by bin (z_p99 at r 0.863 / 0.888 / 0.913 / 0.938 / 0.963):
0.792 / 0.782 / 0.775 / 0.773 / 0.091, against the original's 0.795 / 0.790 / 0.781 / 0.773 /
0.095. The approach tracks the original within 0.008 at every bin and the cliff falls in the
original's own bin. Compare 4A: 0.790 / 0.773 / 0.765 / 0.773 / **0.773** / (0.094 at 0.988) -
the extra bin at full height IS the +0.025 error, and it is gone in iter5.

SLAB rim (original top height 0.128; original overshoot-mass baseline 0.41%):

| surface | top height median z_p99 r [2.70, 2.80] | height error | overshoot mass % (z >= 0.10, r > 2.83) | shoulder fall radius | bins at top height past rim |
|---|---|---|---|---|---|
| original | 0.128 | - | 0.41% | > 3.00 (saturated, sparse rim spread) | 10 |
| iter 2 | 0.123 | -0.005 | 1.10% | 2.988 | 7 |
| iter 3 | 0.126 | -0.002 | 0.77% | 2.988 | 7 |
| 4A | 0.125 | -0.003 | **0.64%** | > 3.00 (saturated) | 9 |
| iter 5 | 0.125 | -0.003 | 0.76% | > 3.00 (saturated) | 10 |

Reading the slab honestly. Iter5's shoulder is 4A's flat overhang, unchanged in shape: z_p99
stays 0.129-0.135 from the rim out to r 2.988. The overshoot MASS moved the wrong way (0.64% ->
0.76%, still inside the 0.82% gate): the finer cage puts ~3.6x more evaluated vertices
everywhere including the overhang, and the overhang itself did not shrink, so its share of
top-band mass grew. The inward ring placement did not trim the overhang, because the overhang is
cage material OUTSIDE the rim circle at top height (the shrinkwrapped cage follows the scan's
rim-side band past the top edge), not an artefact of where the crease ring sits. That mechanism
is an interpretation consistent with all five iterations' profiles; what is measured is that
neither resolution (0.09 -> 0.045 -> 0.025) nor ring placement changed the shoulder's shape.

A machinery caveat that matters for the gate below: the ORIGINAL's own z_p99 profile also holds
top height for 10 bins past the rim and its fall radius also saturates - past the rim the
original has only sparse rim-spread points, and a 99th percentile of a sparse bin sits at top
height. So the z_p99 shoulder-break gate, as operationalised in RESULTS4, cannot distinguish
the original from a fitted overhang; it fails them identically. The discriminative slab measure
is the overshoot MASS (original 0.41% baseline vs fitted 0.64-1.10%), which iter5 passes. This
is recorded as a defect of the gate measure, NOT as a pass for iter5: the gate as written says
FAIL, and it is reported as FAIL below. No gate was loosened retroactively to change a verdict.

## Step 6: gate-by-gate verdicts, iteration 5

Gates as in RESULTS3/RESULTS4 (rim gates: cliff position <= 0.02, approach <= 0.02, slab height
error <= 0.005, slab overshoot mass <= 2x original baseline = 0.82%, shoulder break per
RESULTS4's explicit rule).

| gate | threshold | iter 5 | verdict |
|---|---|---|---|
| feature-line completeness (pre-cage) | every expected edge fitted | carried from iter3 | PASS |
| coverage mean | <= 0.02 | 0.0053 | PASS |
| coverage p95 | <= 0.05 | 0.0137 | PASS |
| overshoot mean | <= 0.02 | 0.0162 | PASS |
| overshoot p95 | <= 0.08 | 0.0555 | PASS |
| creased cage edges | <= 25% | 1.17% | PASS |
| core cliff position error | <= 0.02 | **0.000** | **PASS (first time with rim engaged)** |
| core approach error | <= 0.02 | 0.0050 | PASS |
| slab top height error | <= 0.005 | -0.003 | PASS |
| slab overshoot mass | <= 0.82% | 0.76% | PASS (marginal; worse than 4A's 0.64%) |
| slab shoulder break | break within 4 bins past rim | flat overhang, 10 bins at top height | **FAIL** |
| feature/render check | slab rim + core top read as edges | see below | **FAIL** |

Render judgement (`render_fitted5_zoom.png` / `render_fitted5.png` vs
`render_original2_zoom.png` and `render_fitted4a_zoom.png`, identical cameras): iter5's slab is
the most defined disc of any iteration - its silhouette edge is crisper than 4A's and the
concentric top features, columns, and base ring all read cleanly. Two things still fail the
spec's wording. In profile the slab rim still does not BREAK - it meets the side through the
same rounded lip as 4A, which is exactly what the shoulder profile numbers say independently -
and the core top still reads as a soft stub rather than an edged cap, despite its profile
numbers now matching the original bin for bin (the render camera sees the core top mostly from
above, where its sloping, noisy cap dominates the read). A new cosmetic cost also appears at
0.025: the finer cage follows scan noise more closely, so the fitted surfaces are visibly more
speckled than 4A's. **Overall: prop 5 does NOT ship under the draft gates** (shoulder break +
render). It passes 10 of 12 gates, more than any previous iteration, and its core rim is the
first fully correct hard edge the subprocess has produced. Fallback stands.

## Revised spec changes (from iteration 5; [NEW] / [CHANGED] / [CONFIRMED] against RESULTS4.md)

- Step 6 (creases) [CONFIRMED + RULE]: **place crease rings half a cell inside the measured
  rim** - outer rims at R - cell/2, inner rims at R + cell/2 (inside = toward the bounded
  surface). Measured basis: at cell 0.025 with the ring on the rim's true radius the evaluated
  cliff had landed +0.025 out at both coarser cells; with the ring at R - 0.0125 the cliff
  position error is 0.000, the approach error is the best recorded (0.0050), and the plateau is
  the closest to the original (0.792 vs 0.795). Stated precision limit: the push measured
  +0.025 (one profile bin) at BOTH 0.09 and 0.045 cells, so at bin resolution the push does not
  visibly scale with cell size; the confirmed statement is that a half-cell-inside placement at
  0.025 cancels it without inward overshoot. The inner-rim (+r) direction is geometrically
  argued and applied (idx 1, 3) but NOT independently measured by any gate - treat it as
  provisional until a prop with a gated inner rim tests it.
- Step 4 (cage) [CHANGED - the resolution rule, final form]: RESULTS4's rule "cell <= the rim's
  measured transition width" was tested at exactly that size (0.025 = the 0.025 transition
  width) and is **not sufficient, and not the right rule**. What five iterations now support:
  (1) Surface fidelity (coverage, approach, plateau) scales with cell size at least down to
  0.025, with no floor found - resolution buys fidelity, predictably, at ~x3.6 cage verts and
  ~x3 runtime per halving. (2) Rim POSITION is governed by ring placement, not cell size
  (fixed by the rule above). (3) A shoulder BREAK at a surface-ending rim (slab type) was not
  produced at ANY tested cell (0.09 / 0.045 / 0.025) nor by ring placement: the fitted surface
  carries top-height material past the rim because the voxel cage itself extends past the top
  edge, following the scan's rim-side band. **Do not specify resolution as the fix for a
  non-breaking shoulder.** The named next lever, recorded not tried: trim the cage at
  surface-ending rims - delete or pull in cage material outside the rim circle above the rim's
  mid-height line before subdivision - so there is no top-height material past the rim to
  evaluate. Until that is tested, the spec expectation stands: slab-type rims will carry a
  top-height overhang, gated by mass (below), not by break.
- Error gates [CHANGED]: the slab shoulder gate moves from the z_p99 break test to the
  overshoot-MASS test as the operative gate, because the z_p99 test fails the ORIGINAL
  identically (10 bins at top height, saturated fall radius - sparse rim-spread points dominate
  a 99th percentile). Operative slab gates: top height error <= 0.005 AND overshoot mass
  <= 2x the original's own rim-spread baseline (iter5: 0.76% vs 0.82% limit, PASS). The z_p99
  shoulder profile is still REPORTED for every run (shape record), and the render check remains
  a separate human gate. This change is justified by the machinery defect measured above; it is
  recorded here prospectively and was NOT applied to iter5's own verdict, which stands as FAIL
  under the gates as written when it ran.
- Cost rule [NEW]: budget the cage resolution as a cost decision, not only an accuracy one.
  Measured on this object: cell 0.09 -> 10,770 cage verts / ~6 s; 0.045 -> 50,288 / 12.9 s;
  0.025 -> 183,122 / 37.6 s and a 2.96M-vert evaluation. At 0.025 the "cage" is no longer a
  coarse hand-editable control cage in the original SubD sense - it is a dense fitted mesh with
  creases. The spec must state the tension plainly: on this object the resolution the rims
  reward (<= 0.045 for fit gates, 0.025 for best rim fidelity) already costs 50k-183k cage
  verts. If a coarse editable cage is a hard product requirement, this object's honest
  expectation at coarse resolution is iter3's result set (fit gates marginal, rim position
  fixed only by the placement rule), not iter5's.

## Honest limits

1. The cliff-position verdicts across all iterations sit at the sharpness machinery's bin
   resolution (0.025): iter5's 0.000 means "same bin as the original", and a true error of up
   to ~0.012 either way would read identically. The gate (<= 0.02) is below the bin width;
   finer profile bins were again not introduced, to keep the five-surface comparison identical.
2. The inner-rim placement offsets (+0.0125 on idx 1 and 3) are unmeasured by any gate: no
   measure in the suite grades those rims' positions. Their inclusion follows the geometric
   rule, and if the rule's direction were wrong for inner rims, this run could not show it.
3. The slab-overhang mechanism (cage material past the rim at top height) is an interpretation
   fitted to five iterations of profiles, not a directly measured fact; the directly measured
   facts are the shoulder's shape invariance across resolutions and placements, and the mass
   numbers. The proposed cage-trim fix is untested.
4. Slab overshoot mass got WORSE from 4A to iter5 (0.64% -> 0.76%) while every other slab and
   fit measure improved or held. It passes its gate marginally. Any further resolution increase
   should expect this trend to continue unless the overhang itself is addressed.
5. The render gate remains a human judgement at two fixed cameras, and it now disagrees with
   the core profile numbers (which match the original bin for bin while the core top still
   reads soft from above). Both are reported; neither was suppressed to favour the other.
6. Peak memory (10.26 GB) is the whole Blender process including the 3.8M-vert crop and
   3.5M-vert target imports; iter4's 5.74 GB was a two-variant process figure, so the memory
   comparison across iterations is approximate, unlike the runtime and count comparisons.
7. Everything from iterations 1-4 still applies: geometric mask instead of segmentation; snap
   tolerance is hard and creased-loop closure still not measured; Eevee renders; no held-out
   photo pixel verification; uncalibrated COLMAP units; the formwork ring is
   present-but-unidentified; the bias compensation step remains a measured no-op.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS5.md` - this file
- `fit_stats5.json` - Blender-side numbers (cage stage, per-circle snap counts, ring offsets,
  crease, bias, fit stats, runtimes, peak memory)
- `iter5_sharpness.json` - z_p99 profiles and rim measures for original / iter2 / iter3 / 4A /
  iter5, including the explicit shoulder-break gate fields
- `prop5_cage.ply` - 7.0 MB (the 0.025 cage with creases, triangulated export);
  `prop5_subdivided.ply` - 112.7 MB
- `render_fitted5.png`, `render_fitted5_zoom.png` (Eevee; cameras identical to iterations 1-4)
- `scripts/iter5_blender.py`, `scripts/iter5_sharpness.py`
- On the Mac (`~/splat2world-prop-prototype/`, tmux session `propproto`): `prop5_cage.blend`
  (476 MB - embeds the full crop and the tower-only mesh, which is why it stays on the Mac),
  plus `proto_iter5.log` and copies of the outputs above
