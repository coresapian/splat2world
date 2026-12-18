# splat2world prop subprocess prototype, ITERATION 6: RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Iteration 6, trim the cage outside the
rim. Delete or pull in cage material beyond the slab rim circle before subdivision, keeping
everything else from iteration 5, and judge with the corrected slab gate, overshoot mass
against twice the original baseline, alongside the shoulder profile numbers. This is the last
named lever; if the shoulder still does not break after the material is gone, the case is
closed with evidence: the limit is the scan."

Build: iteration 5's script with ONE added step (`scripts/iter6_blender.py`, diff against
`iter5_blender.py` is only the trim function, its call, and iteration-6 names). Same feature
set (`feature_lines3.json`, 13 circles, completeness PASS carried), same tower-only target
(3,516,258 verts), same voxel 0.025 cage, shrinkwrap, bias protocol, snap tolerance 0.025,
half-cell-inside ring offsets, crease rule, Catmull-Clark level 2, object-only fit protocol
(150,000 samples each way), same cameras. The build reproduced iteration 5 exactly before the
trim: cage 183,122 verts / 185,326 faces / 100% quads, snapped 3,805 verts (slab rim 122,
core rim 134), creased 4,343 / 370,652 edges = 1.17%, bias before +0.0013. Blender 5.2.2 LTS
on the Mac, headless, tmux session `propproto` (log `proto_iter6.log`, exit 0, variant time
36.8 s, peak process memory 12.00 GB). Iterations 1-5 files untouched.

**Headline**: the trim works. Removing the cage material past the slab rim makes the shoulder
break - immediately, in the first profile bin past the rim - and the slab overshoot mass falls
from 0.76% to **0.0%**. Every measured gate in the corrected gate set passes, the first time
any prop has done that. Prop 6 still does **NOT** ship, on one gate only: the human
render/feature gate, and only on its core-top component (the slab component now passes). The
shoulder question the user posed is answered the other way from the closing branch: the limit was
not the scan, it was cage material that should not have been there.

## The three questions, answered plainly

**(a) Did removing the material make the shoulder break? YES.** Slab z_p99 past the rim
(r 2.813 / 2.838 / 2.863 / 2.888 / 2.913 / 2.938 / 2.963 / 2.988), identical machinery:

| surface | 2.813 | 2.838 | 2.863 | 2.888 | 2.913 | 2.938 | 2.963 | 2.988 |
|---|---|---|---|---|---|---|---|---|
| original | 0.137 | 0.142 | 0.140 | 0.134 | 0.131 | 0.142 | 0.141 | 0.130 |
| iter 5 | 0.133 | 0.135 | 0.133 | 0.129 | 0.129 | 0.132 | 0.133 | 0.129 |
| **iter 6** | **-0.044** | **-0.224** | **-0.244** | **-0.248** | **-0.588** | **-0.605** | **-0.620** | **-0.627** |

Iter6's fitted surface leaves the top band in the first bin past the rim and falls
monotonically toward the underside and pit levels: shoulder fall radius **2.813** (iter5:
saturated > 3.00), bins at top height past the rim **0** (iter5: 10), and even the old,
defective z_p99 break test - which fails the original itself - passes on iter6, because a
dense fitted surface's percentile past the rim is a real surface height, not sparse spread.
Slab overshoot mass (z >= 0.10, r > 2.83, as a share of top-band verts): original baseline
0.41%, iter2 1.10%, iter3 0.77%, 4A 0.64%, iter5 0.76%, **iter6 0.0%** - not one evaluated
vertex sits at top height past r 2.83. The mechanism interpretation from iterations 4-5 is
now a measured fact: the overhang WAS the cage material outside the rim circle at top height.

**(b) Did the trim damage anything else? Essentially no.** Object-only fit is iteration 5's
to three decimals: coverage mean 0.0054 (iter5 0.0053), p95 0.0138 (0.0137); overshoot mean
0.0162, p95 0.0555, max 0.3176 - identical to iter5. Core rim measures are identical to
iter5 in every field (plateau 0.792, cliff position error 0.000, approach error 0.0050).
Slab top height unchanged (median 0.125, error -0.003). No holes or artefacts at the trim
boundary in either render; the pull-in kept the cage closed, and the evaluated mesh is the
same 2,963,012 verts / 5,930,432 tris as iter5. One honest exception: coverage MAX rose from
0.0692 (iter5) to 0.2613 - the single worst object point is now far from the fitted surface.
That point sits in the trimmed rim-spread region: the scan's own sparse spread points past
the rim no longer have fitted material near them, which is the trim working as intended, but
it is recorded here as the one number that moved the wrong way.

**(c) Does prop 6 ship? NO - by one gate, and it is the human one.** Under the corrected gate
set (table below) prop 6 passes every measured gate: completeness, both coverage gates, both
overshoot gates, crease selectivity, core cliff position, core approach, slab height, and the
corrected slab gate (overshoot mass 0.0% vs the 0.82% limit). The render/feature gate is
split by component this time, because the components now genuinely differ: the **slab rim
component PASSES** (crisp disc silhouette in both renders, and the profile break above is
the same fact measured); the **core top component FAILS**, exactly as in iter5 - the core
top still reads as a soft stub from these cameras, while its profile numbers match the
original bin for bin. That disagreement between the render read and the core numbers was
already recorded in iter5 and is not resolved here; the trim never touched the core. So the
verdict is: **prop 6 does not ship under the gates as written, and the only remaining failure
is a human render judgement on a part whose every measurement passes.** Whether that gate
should keep veto power over a fully measured pass is a spec decision for the user, recorded in
the final spec below as an open decision, not silently resolved by this run.

## Step 1: the trim, defined precisely

**Band**: cage vertices with radius r > 2.800 (the fitted slab top rim circle, idx 11) AND
z > -0.0207 (idx 4, the rim mid-height line). That is material beyond the rim at slab-top
heights. Everything else is untouched by construction: the slab side wall below the
mid-height line, the underside ring (idx 8 at z -0.045), the columns, the base ring, and the
ground sheet all sit below the band or inside the radius.

**Operation: pull-in (option b).** Each band vertex is moved radially inward onto
r = 2.7875 - the idx-11 crease ring's own snap radius - preserving its angle and its z.
Pulled material therefore lands exactly on the creased ring, and by the confirmed placement
rule the evaluated edge is expected at the true rim. Pull-in was chosen over deletion
because it keeps the cage closed: deletion would have removed 309 faces outright and left
an open boundary at the slab's most important edge.

**Counts**: 542 cage vertices pulled in; 821 cage faces have at least one pulled vertex;
309 faces are the ones deletion would have removed; maximum radius in the band before the
trim 3.0+ (cage edge), vertices beyond the rim in the band after the trim: **0**. Cage counts
unchanged (183,122 verts / 185,326 faces) - pull-in moves vertices, it does not add or
remove any.

**Order: after shrinkwrap + snap + crease, immediately before subdivision.** Reason, as
planned: shrinkwrap after a pull-in would drag the pulled vertices back out onto the scan's
rim-spread points beyond the rim (the scan has real, sparse points there - the original's
own profile holds z_p99 ~0.13-0.14 out to r 2.988 on a few hundred points per bin), defeating
the trim. Trimming last preserves iteration 5's fit everywhere else, which the identical fit
statistics above confirm it did.

**Core rim: checked, NOT trimmed.** Measured on the tower-only mesh before the build: at cap
heights (z >= 0.60) there are **zero** vertices past r 0.975 (the first bin past the 0.950
rim contains 53 cap-height vertices, the cliff edge itself; every bin beyond has none, and
z_p99 drops from 0.773 at r 0.938 to 0.095 at r 0.963). The core has no flat-past-rim
signature in the scan, so there is nothing to trim. The slab, by contrast, carries a few
hundred top-height spread points in every bin out to r 3.05 - sparse in the scan, but the
voxel cage plus shrinkwrap turns them into a continuous top-height sheet. That asymmetry is
the whole story of this iteration: the trim is a rim-by-rim decision driven by the profile,
not a blanket step.

## Step 2: fit statistics, all iterations

Object-only protocol, 150,000 samples each way, scene units (slab radius 2.75). Iteration 1
was ground-included (marked *); iters 2-6 share the object-only protocol.

| direction | iter 1* | iter 2 | iter 3 | 4A | iter 5 | iter 6 |
|---|---|---|---|---|---|---|
| coverage mean | 0.0128* | 0.0178 | 0.0178 | 0.0087 | 0.0053 | 0.0054 |
| coverage p95 | 0.0294* | 0.0468 | 0.0469 | 0.0221 | 0.0137 | 0.0138 |
| coverage median / max | - | 0.0130 / 0.2142 | 0.0131 / 0.2142 | 0.0066 / 0.0881 | 0.0040 / 0.0692 | 0.0040 / 0.2613 |
| overshoot mean | 0.0192* | 0.0220 | 0.0221 | 0.0172 | 0.0162 | 0.0162 |
| overshoot p95 | 0.0691* | 0.0680 | 0.0680 | 0.0552 | 0.0555 | 0.0555 |
| overshoot median / max | - | 0.0133 / 0.2561 | 0.0134 / 0.2561 | 0.0102 / 0.3003 | 0.0090 / 0.3176 | 0.0091 / 0.3176 |

## Step 3: rim sharpness, six surfaces (identical machinery, iter6_sharpness.json)

CORE rim (original cliff position 0.9505):

| surface | plateau | cliff pos err | approach err |
|---|---|---|---|
| original | 0.795 | - | 0 |
| iter 2 | 0.781 | 0.000 | 0.0207 |
| iter 3 | 0.777 | +0.025 | 0.0125 |
| 4A | 0.790 | +0.025 | 0.0083 |
| iter 5 | 0.792 | 0.000 | 0.0050 |
| iter 6 | 0.792 | 0.000 | 0.0050 |

SLAB rim (original top height 0.128; original overshoot-mass baseline 0.41%):

| surface | top height err | overshoot mass | fall radius | bins at top height past rim |
|---|---|---|---|---|
| original | - | 0.41% | > 3.00 (sparse spread) | 10 |
| iter 2 | -0.005 | 1.10% | 2.988 | 7 |
| iter 3 | -0.002 | 0.77% | 2.988 | 7 |
| 4A | -0.003 | 0.64% | > 3.00 | 9 |
| iter 5 | -0.003 | 0.76% | > 3.00 | 10 |
| **iter 6** | -0.003 | **0.0%** | **2.813** | **0** |

## Step 4: gate-by-gate verdicts, iteration 6 (corrected gate set)

The corrected set is iteration 5's gates with the defective z_p99 shoulder-break test
replaced by the overshoot-mass gate as the operative slab gate (RESULTS5's prospective
change, applied here for the first time; iter5's own verdict is not re-judged). The shoulder
profile numbers are reported in Step 3 as evidence alongside.

| gate | threshold | iter 6 | verdict |
|---|---|---|---|
| feature-line completeness (pre-cage) | every expected edge fitted | carried from iter3 | PASS |
| coverage mean | <= 0.02 | 0.0054 | PASS |
| coverage p95 | <= 0.05 | 0.0138 | PASS |
| overshoot mean | <= 0.02 | 0.0162 | PASS |
| overshoot p95 | <= 0.08 | 0.0555 | PASS |
| creased cage edges | <= 25% | 1.17% | PASS |
| core cliff position error | <= 0.02 | 0.000 | PASS |
| core approach error | <= 0.02 | 0.0050 | PASS |
| slab top height error | <= 0.005 | -0.003 | PASS |
| slab overshoot mass (corrected operative gate) | <= 0.82% (2x original) | **0.0%** | PASS |
| feature/render check | slab rim + core top read as edges | slab PASS, core top FAIL (soft stub read, as iter5) | **FAIL** |

**Overall: prop 6 does NOT ship - 10 of 11 gates in the corrected set pass, and the single
failure is the human render gate's core-top component.** It is the first prop to pass every
measured gate. Fallback (cleaned raw segment mesh) stands as the shipped behaviour until the
render-gate question below is decided.

Render judgement (`render_fitted6_zoom.png` / `render_fitted6.png` vs
`render_original2_zoom.png`, `render_fitted5_zoom.png`, identical cameras): the slab disc is
crisp, its silhouette edge is the cleanest of any iteration, the formwork step, columns and
base ring read cleanly, and there is no visible seam, hole, or artefact at the trim boundary
(the pulled ring is indistinguishable in the render, which is what a closed cage should look
like). The core top, untouched by this iteration, still reads as a soft stub from above for
the reason recorded in iter5: the camera sees its sloping, noisy cap, not its cliff, and the
cliff is the part the numbers grade.

## FINAL SPEC: the splat2world SubD prop subprocess (consolidated, iterations 1-6)

This section supersedes the draft spec sections of RESULTS.md through RESULTS5.md. Every
rule below carries the iteration that proved it; anything not measured is marked as such.

**Inputs.** A segmented object (per-object segment from the splat2world segmentation stage -
in production this replaces the prototype's geometric stand-ins), the scene mesh, COLMAP
cameras, and the ground plane. Prototype evidence base: one object (circular concrete tower)
from the smoke-run mesh, prop-local frame (object centre at origin, up = +Z), uncalibrated
COLMAP units throughout (slab radius 2.75 units is the scale reference).

**Step 1 - Localise.** Ground plane by RANSAC on the scene mesh; object centre from the
segment centroid, cross-checked by the camera-ray look-at intersection (iter1: median ray
miss 0.358). Build the prop-local frame.

**Step 2 - Object-only target.** Fit and measure against the object only, never the scene
crop: the prototype's radial/height mask removed 579,185 faces of ground and pit and the
distance statistics changed materially (iter1's ground-included numbers flattered the fit).
Production input is the segmentation stage's per-object output; a geometric mask is a
prototype stand-in and is recorded as such wherever it was used.

**Step 3 - Feature lines, two detectors, both required.** (i) Smoothed normals: face normals
smoothed over a neighbourhood of about cage scale (iter2: 25 iterations of adjacency
averaging, ~0.125 units of path) cut false sharp edges from 28.5% of all edges (raw) to
0.51% at a 15-degree threshold; cluster the sharp points in (radius, height) and fit
circles/lines. Raw face-angle detection is prohibited: at triangle scale the scan is noise
(iter1 creased 92.8% of cage edges from it). (ii) Radial height profile: for rims the normal
field misses - a rim can be rounded in the mesh at cage scale while its height profile still
cliffs - derive the rim from the profile (iter3: slab top rim r 2.800 z +0.134 from the
count collapse at the disc edge; core top outer r 0.950 z +0.773 from the z_p99 cliff).
Profile candidates on a continuous surface (density bumps with no height drop) are rejected,
13 of 13 in iter3. The two detectors are complementary, not alternatives: each found a rim
the other missed.

**Step 4 - Completeness gate, before any cage work.** List the object's expected hard edges
and require a fitted line for each, from either detector, before building anything (iter3:
PASS once the profile rims were added; iter2 would have been stopped here). An expected edge
with no fitted line is a stop, not a surprise discovered in the renders. Presence counts,
identification is preferred: the formwork ring passed on presence in all runs without ever
being positively identified - recorded weakness, accepted for this object.

**Step 5 - Cage: one cage, one snap+crease, at cage scale.** Voxel remesh of the object,
100% quads required (every iteration achieved it). The two-pass route (subdivide, then snap
and crease on the dense mesh) is **rejected** (iter4B: its core-rim coupling collapsed to 12
snapped verts because the once-subdivided surface shrinks inside the cliff, and it ships a
43k-vert cage anyway). Cage resolution is a cost decision with predictable returns, not a
rim fix: fidelity scales with resolution (coverage mean 0.0178 at 0.09 -> 0.0087 at 0.045 ->
0.0053 at 0.025) at ~x3.6 cage verts and ~x3 runtime per halving (10,770 verts/~6 s at 0.09;
50,288/12.9 s at 0.045; 183,122/37.6 s at 0.025, evaluated 2.96M verts). State the tension in
every run plan: at 0.025 the "cage" is a dense fitted mesh, not a coarse hand-editable
control cage. If hand-editability is a hard requirement, run at 0.045 and accept iter4A's
numbers.

**Step 6 - Fit.** Shrinkwrap (nearest surface point, offset 0) onto the object mesh. The
bias-compensation step is measurement-only: signed bias with a shrinkwrap cage measured
+0.0002 to +0.0013 across iterations, a no-op in effect; measure it, do not expect it to
correct anything (iter2's conclusion, confirmed iters 3-6).

**Step 7 - Snap and crease, rings half a cell inside.** Assign cage vertices to the nearest
true feature circle within one cell in (radius, height); project onto the circle's snap
radius, which is the fitted radius displaced half a cell INSIDE the rim (outer rims:
R - cell/2; inner rims: R + cell/2, provisional - no gate has yet measured an inner rim's
position). Crease (crease_edge = 1.0) only edges whose both endpoints snapped to the same
circle. CONFIRMED (iter5): at the true radius the evaluated cliff lands one profile bin
(+0.025) outside the rim at every cell size; half a cell inside puts the cliff position
error at 0.000 with the best approach error recorded (0.0050) and no inward overshoot.
Selectivity gate: a run creasing more than 25% of cage edges is rejected as a failed
detection (iter1: 92.8% would be rejected; iters 2-6: 14.61%, 14.61%, 3.99%, 1.17%, 1.17%).

**Step 8 - Trim at surface-ending rims, profile-driven, after snap, before subdivision.**
For each outer rim, read its radial profile in the SOURCE mesh: if top-height material
extends past the rim (the slab signature: a few hundred top-band points in every bin past
the rim, which the cage densifies into a sheet), trim the cage - pull every cage vertex
beyond the rim circle and above the rim's mid-height line radially inward onto the crease
ring's snap radius, preserving angle and z. If the profile cliffs cleanly (the core
signature: zero cap-height vertices past the rim), do not trim that rim. Order is part of
the rule: trim AFTER shrinkwrap and snap, immediately before subdivision, because
shrinkwrap would otherwise pull trimmed vertices back out onto the rim-spread points.
CONFIRMED (iter6): shoulder fall radius > 3.00 -> 2.813, bins at top height past the rim
10 -> 0, slab overshoot mass 0.76% -> 0.0%, with fit, core measures, and cage closure
undamaged. Pull-in is the specified operation (keeps the cage closed); deletion is not
(it opens the boundary at the rim).

**Step 9 - Subdivide and export.** Catmull-Clark level 2. Export the cage (.blend plus cage
PLY, creases stored as crease_edge) and the subdivided GLB/PLY. The master scene mesh is
never modified by this subprocess.

**Gates (operative set, as corrected in iter5 and applied in iter6).** All measured on the
object only, 150,000 samples each way unless stated:
- completeness (Step 4): PASS required before cage work.
- coverage (object -> fitted): mean <= 0.02, p95 <= 0.05.
- overshoot (fitted -> object): mean <= 0.02, p95 <= 0.08.
- crease selectivity: creased edges <= 25% of cage edges.
- rim position (per gated rim): cliff position error <= 0.02 (at the 0.025 profile-bin
  resolution; finer bins are future work, recorded in every iteration's limits).
- rim approach error <= 0.02; slab-type top height error <= 0.005.
- slab-type overshoot mass: <= 2x the original's own rim-spread baseline (this object:
  0.82% limit). This replaces the z_p99 shoulder-break test, which is defective - it fails
  the original mesh identically because sparse rim-spread points dominate a 99th
  percentile. The z_p99 shoulder profile is still reported for every run as the shape
  record, and was the evidence that convicted and then vindicated the trim.
- render/feature check: same-camera render pair (original vs fitted), human-read.
  **OPEN DECISION (for the user)**: in iter6 every measured gate passes and the render gate
  fails on the core top alone, whose profile numbers match the original bin for bin - the
  gate reads a sloping noisy cap from above, the numbers grade its cliff from the side.
  The spec does not resolve whether the render gate keeps veto power in that situation.
  Until it is decided, the render gate stands and a prop in this situation does not ship.

  **DECIDED (the user, 2026-11-30, button pick: "Ship prop 6: measured gates rule, render
  gate becomes advisory")**: when every measured gate passes, the render/feature check
  is advisory. A failed render read is recorded in the prop's metadata as a named
  warning (for prop 6: "render: core top reads soft from above, profile matches the
  original bin for bin") and does not block shipping. The render check is still run and
  still reported for every prop; it keeps veto power only when at least one measured
  gate also fails, in which case the fallback rule applies as before. Under this rule
  **prop 6 SHIPS**: deliverables are `prop6_cage.ply`, `prop6_subdivided.ply`, and
  `prop6_metadata.json` in this folder (plus `prop6_cage.blend` on the Mac). The
  earlier statements in this file that prop 6 does not ship record the position before
  this decision and are superseded by it.

**Fallback rule.** If any gate fails, the subprocess returns the Phase 7 cleaned raw segment
mesh for that object, with the failed scores recorded in metadata, instead of a subdivided
prop. Iterations 1-5 all shipped the fallback under this rule; iteration 6 is the first run
where the fallback is held back by a single human gate rather than by measurements.

**Cost table (this object, measured).**

| cell | cage verts | evaluated verts | variant wall time | peak memory |
|---|---|---|---|---|
| 0.09 | 10,770 | 172,530 | ~6 s | - |
| 0.045 | 50,288 | 811,178 | 12.9 s | 5.74 GB (two-variant process) |
| 0.025 | 183,122 | 2,963,012 | 36.8-37.6 s | 10.26-12.00 GB (whole process incl. imports) |

## Honest limits

1. The prototype question closes on the shoulder, not on everything. The trim lever was the
   last named lever and it worked; the case is NOT closed in the user's closing sense ("the
   limit is the scan") - the scan's rim spread caused the defect, but a cage step fixed it,
   so the limit was the process, and the process now contains the fix.
2. Prop 6 still does not ship: the render/feature gate fails on the core top. That gate is a
   human judgement at two fixed cameras, it disagrees with the core's bin-for-bin profile
   match, and both facts are reported. No gate was loosened to change this verdict; the one
   gate change in this run (slab mass for the z_p99 break test) was recorded prospectively
   in RESULTS5 before iter6 ran, on a measured machinery defect.
3. Coverage max (single worst point) worsened under the trim, 0.0692 -> 0.2613, because
   rim-spread scan points lost their nearby fitted material. Means and percentiles are
   unaffected, but a future gate on worst-point distance would catch this and should be
   debated with the rim-spread points' status (real surface vs spread noise) made explicit.
4. The trim band is defined from this object's two slab lines (rim circle, mid-height line).
   Generalising the band rule to non-circular objects and to rims without a fitted
   mid-height line is untested; the profile-signature test (material past the rim: yes/no)
   is the portable part.
5. One object, one scene, one mesh source (the smoke run's GOF-extracted mesh). Nothing
   here has been run on the full run's TSDF mesh, on a true segmentation output, or on a
   non-rotationally-symmetric object. The circles-first feature machinery is fitted to this
   object's symmetry; the smoothed-normal and profile detectors are general, their
   clustering into circles is not.
6. All prior limits stand: cliff verdicts at 0.025 bin resolution (the 0.02 gate sits below
   the bin width); inner-rim placement offsets unmeasured by any gate; creased-loop closure
   unmeasured; Eevee renders, no Cycles, no held-out photo pixel verification; uncalibrated
   COLMAP units; formwork ring present-but-unidentified; bias compensation a measured no-op.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS6.md` - this file
- `fit_stats6.json` - Blender-side numbers (cage, snap per circle, ring offsets, crease,
  trim counts, bias, fit stats, runtime, peak memory)
- `iter6_sharpness.json` - z_p99 profiles and rim measures for original / iter2 / iter3 /
  4A / iter5 / iter6
- `prop6_cage.ply` - 7.0 MB (the trimmed 0.025 cage with creases, triangulated export);
  `prop6_subdivided.ply` - 112.7 MB
- `render_fitted6.png`, `render_fitted6_zoom.png` (Eevee; cameras identical to iters 1-5)
- `scripts/iter6_blender.py`, `scripts/iter6_sharpness.py`
- On the Mac (`~/splat2world-prop-prototype/`, tmux session `propproto`): `prop6_cage.blend`
  (embeds the full crop and the tower-only mesh, which is why it stays on the Mac), plus
  `proto_iter6.log` and copies of the outputs above
