# splat2world prop subprocess prototype, ITERATION 3: RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Iteration 3: derive the missing rims from the radial height profile."
The ONLY change from iteration 2 is where the two missing rims come from: the radial height profile of the
tower-only mesh instead of the smoothed normal field. Everything else (tower-only target, voxel remesh 0.09,
shrinkwrap, snap tolerance 0.09 in (r, z), crease rule, Catmull-Clark level 2, cameras, gates) is identical,
so the comparison isolates that one change. Blender 5.2.2 LTS on the Mac, headless, tmux session `propproto`
(log `proto_iter3.log`). Iteration 1-2 files untouched.
New scripts: `scripts/iter3_profile.py`, `scripts/iter3_feature_lines.py`, `scripts/iter3_blender.py`
(iteration 2's Blender script with only paths, names, and the circle source changed),
`scripts/iter3_sharpness.py`. Profile work ran on this VM against `tower_only2.ply` (same content as the
Mac's `tower_only.ply`), transformed with iteration 1/2's exact local frame constants.

**Headline**: the profile DID support both rims, at positions that correct two iteration-1/2 beliefs, and
the completeness gate passes for the first time. The enlarged crease set measurably improves rim fidelity
on the approach side (core approach error 0.0207 -> 0.0125, slab top height error -0.005 -> -0.002, slab
top-height overshoot mass 1.10% -> 0.77% vs the original's own 0.41% baseline), at the cost of the core
cliff landing one radial bin (0.025) too far out. But the zoom renders of iterations 2 and 3 are nearly
indistinguishable: the slab rim still does not READ as a sharp edge, and the overshoot-mean gate still
fails marginally. **Prop 3 would still NOT ship**; the fallback stands. The remaining defect is no longer
missing feature lines - it is that a 0.09-voxel cage plus level-2 Catmull-Clark cannot express a rim
sharper than roughly one cage cell, no matter how exactly the crease ring is placed.

## Step 1: the two rims from the radial height profile (iter3_profile.py)

Method: tower-only vertices in the prop-local frame (3,516,258 verts; local z range -0.787..+1.060,
r range 0.004..3.060). Radial bins 0.025 wide. Per bin: vertex count, z_max, z_p99, z_p999, and count in a
top band. Two derivation rules were run; the first (naive z-mode top band) is reported because it failed
instructively, the refined rules are what was used.

### Slab top rim

The naive rule failed: the z-mode of points at r in [1.0, 2.5] is **z = -0.01** (309,984 points in the peak
0.02 bin) - that is the dense rim-side band of the slab, not its top surface. The top surface is read from
z_p99(r) instead: flat at **0.127-0.136** across the whole disc. Profile around the rim (bin width 0.025):

| r_mid | count | z_max | z_p99 | count in band z in [-0.07, +0.05] |
|---|---|---|---|---|
| 2.412 | 30,291 | 0.159 | 0.135 | 14,210 |
| 2.512 | 32,082 | 0.162 | 0.136 | 11,741 |
| 2.612 | 31,190 | 0.154 | 0.132 | 10,768 |
| 2.712 | 30,408 | 0.150 | 0.129 | 10,699 |
| 2.762 | 28,552 | 0.145 | 0.127 | 10,780 |
| 2.787 | 27,175 | 0.150 | 0.128 | 10,384 |
| 2.812 | 6,365 | 0.147 | 0.137 | 2,323 |
| 2.837 | 698 | 0.145 | 0.142 | 2 |
| 2.862 | 376 | 0.140 | 0.140 | 0 |
| 2.912 | 294 | 0.132 | 0.131 | 0 |

(Full table r 2.30-3.05 in `iter3_profile.json`.) Refined rule: rim radius = outer edge of the last bin
whose total count is >= 50% of the interior median count (31,109 over r 2.40-2.60) - the count collapses
27,175 -> 6,365 -> 698 across two bins; rim height = median z_p99 over r 2.40-2.75.
**Derived slab top rim: radius 2.800 +/- 0.03, z +0.134 +/- 0.013.** Support: 6,991 mesh vertices lie
within 0.06 in (r, z) of this circle.
Cross-checks: radius agrees with iteration 2's smoothed-normal slab rim circle (2.742, -0.021) to 0.06 -
but that circle is the rim's MID-height line; the profile separates the top edge (z +0.134) from it.
Iteration 1's ground-frame profile ("slab top surface H 0.05..0.35") is consistent with a top surface at
0.134 plus the rim spread it reported. Photos (frame_000001 / frame_000077): the slab is a flat-topped
disc whose top edge is its outermost ring - consistent.

### Core top rim

There is no flat core-top plateau: z_p99(r) SLOPES from 0.903 at r 0.46 down to 0.773 at r 0.94 (the core
top is dished / its formwork cap slopes), then falls off a cliff. Profile around the rim:

| r_mid | count | z_max | z_p99 | z_p999 |
|---|---|---|---|---|
| 0.763 | 23,249 | 0.821 | 0.818 | 0.820 |
| 0.838 | 27,950 | 0.805 | 0.799 | 0.801 |
| 0.913 | 43,520 | 0.786 | 0.781 | 0.784 |
| 0.938 | 42,526 | 0.778 | 0.773 | 0.776 |
| 0.963 | 32,304 | 0.753 | 0.095 | 0.751 |
| 0.988 | 31,443 | 0.114 | 0.097 | 0.111 |
| 1.088 | 38,104 | 0.192 | 0.164 | 0.188 |

Rule: rim radius = midpoint between the last bin whose z_p99 >= 0.5 (core surface dominates the bin:
r 0.938, z_p99 0.773) and the first bin below 0.5 (r 0.963, z_p99 0.095 - the bin is already dominated by
slab-level points, its z_p999 0.751 is the cliff edge itself); rim height = z_p99 of the last inside bin.
**Derived core top outer rim: radius 0.950 +/- 0.025, z +0.773 +/- 0.02.** Support: 20,602 vertices within
0.06 in (r, z). (The naive top-band rule independently gave radius 0.938, z 0.79 - same rim, cruder z.)
Cross-check against the expected value: iteration 1's "core radius ~0.85, top at H ~1.1" is **NOT
supported as the outer wall top**. Points above z 0.95 exist only at r <= 0.331 (28,323 verts, z_max
1.060) - a central boss on the core top (visible in the top-down photo as the hub with radial timbers),
not the outer wall. The outer wall top edge is at r 0.95, z 0.77. Iteration 2's "core top outer rim"
circle (0.662, +0.842) is a line ON the sloping core top, not its outer edge; both are now in the set.

### Other rims from the profile scan

A (r, z) density scan (0.03 bins, cells >= 3,000 points, > 0.12 from every known line) produced 13
candidates, e.g. (1.545, -0.025, 77,093 points per 3x3 block), (2.115, -0.025), (1.485, +0.095),
(0.675, -0.025). **All 13 are rejected as rims**: every one lies on a continuous horizontal surface (slab
top at z ~ +0.095, slab body at z ~ -0.025) where z_p99(r) shows no drop within +/- 0.1 in radius - they
are surface-density maxima, not edges. A rim requires a height discontinuity across radius; none of the
13 has one. No third detector-missed rim with strong support exists in this profile.

## Step 2: feature-line completeness gate (BEFORE cage work, iter3_feature_lines.py)

Expected feature list for this object vs the enlarged set (11 smoothed-normal circles + 2 profile rims =
**13 circles**):

| expected feature | found | source |
|---|---|---|
| slab top rim | YES | profile (2.800, +0.134); missed by smoothed normals |
| slab bottom / underside rim | YES | smoothed normals (2.608, -0.045); rim line (2.742, -0.021) |
| formwork ring | YES, unidentified | smoothed normals candidates (1.046, +0.045) and (1.796, -0.058) are in the used set but were never positively identified (iter2 limit 2, unchanged) |
| core top inner rim | YES | smoothed normals (0.497, +0.869) |
| core top outer rim | YES | profile (0.950, +0.773); smoothed normals also gave the on-slope line (0.662, +0.842) |
| base ring top edge | YES | smoothed normals (2.141, -0.346) and (2.291, -0.327) |

**Verdict: PASS** - every expected hard edge has at least one fitted line before any cage work (formwork
ring present-but-unidentified, recorded). Iteration 2 would have been flagged at this gate with 2 missing.

## Step 3: rebuild, identical to iteration 2 except the circle set (iter3_blender.py)

- Cage: voxel remesh 0.09 of the tower-only mesh -> **10,770 verts / 10,784 faces, 100% quads** (bit-for-bit
  the iteration 2 cage, as required for a clean comparison). Shrinkwrap applied; bias before compensation
  +0.0002 (no-op offset -0.0002 applied, same as iter2).
- Snap (tolerance 0.09 in (r, z), nearest circle wins): **2,395 verts** (iter2: 2,281). Per circle, iter2
  circles unchanged (313, 75, 366, 97, 362, 128, 0, 363, 358, 113, 106); the two profile rims snapped
  **63 verts (slab top rim)** and **51 verts (core top rim)** - small counts: at 0.09 cage resolution few
  cage vertices fall within one voxel of the exact rim lines.
- Creases (both endpoints on the same circle): **3,151 of 21,568 edges = 14.61%** (iter2: 13.88%; gate
  <= 25% PASS).
- Catmull-Clark level 2: **172,530 verts, 345,088 triangles** (same as iter2). Bias after: +0.0004 signed,
  0.0124 mean absolute (iter2: +0.0002 / 0.0123).

## Step 4: gates - fit stats, three iterations side by side

Object-only protocol (150,000 samples each way, mathutils KDTree, scene units, slab radius 2.75).
Iteration 1 was measured ground-included (its protocol flattered it); iter1 rows marked *.

| direction | iter 1* | iter 2 | iter 3 |
|---|---|---|---|
| coverage (object -> fitted) mean | 0.0128* | 0.0178 | 0.0178 |
| coverage p95 | 0.0294* | 0.0468 | 0.0469 |
| coverage median / max | - | 0.0130 / 0.2142 | 0.0131 / 0.2142 |
| overshoot (fitted -> object) mean | 0.0192* | 0.0220 | 0.0221 |
| overshoot p95 | 0.0691* | 0.0680 | 0.0680 |
| overshoot median / max | - | 0.0133 / 0.2561 | 0.0134 / 0.2561 |

The distance statistics are, to three decimals, IDENTICAL between iterations 2 and 3. The two added rims
touch 114 cage vertices out of 10,770; they cannot move global distance statistics, and they do not.
Whatever iteration 3 changes lives entirely at the rims - which is what the sharpness measures below are
for. (Ground-included iter3 numbers, for the record: coverage 0.0310 / p95 0.1472, overshoot 0.0218 /
0.0650 - same as iter2, same by-design cause.)

### Rim sharpness (iter3_sharpness.py - exact measures)

From the radial z_p99(r) curve in 0.025 bins, computed identically for all three surfaces. (A first
window-slope version of this measure was discarded for the slab: outside the slab rim the original has
almost no points and the mask kept only z >= 0.12 there, so an outside-window z_p99 is meaningless. The
measures below are the ones the data supports.)

CORE rim - cliff measures (plateau = median z_p99 over r [0.80, 0.93]; outside = median over [1.01, 1.14];
cliff = midpoint between last bin >= outside + 90% of drop and first bin <= outside + 10%):

| surface | plateau | cliff position | position error | transition width | approach error (mean abs z_p99 diff vs original, r 0.80-0.938) |
|---|---|---|---|---|---|
| original | 0.795 | 0.9505 | - | 0.025 (1 bin) | 0 |
| iter 2 fitted | 0.781 | 0.9505 | 0.000 | 0.025 | 0.0207 |
| iter 3 fitted | 0.777 | 0.9755 | +0.025 | 0.025 | 0.0125 |

Reading: all three surfaces drop within a single 0.025 bin - the cliff WIDTH was never the problem. The
defects are in the approach and the position. Iteration 2 sags toward the rim (z_p99 at r 0.913/0.938 =
0.750/0.734 vs the original's 0.781/0.773). Iteration 3 holds the plateau (0.772/0.773/0.773 across
r 0.913-0.963, matching the original within 0.009) - the profile rim's crease ring does hold the surface
up - but the whole cliff lands one bin too far out (position error +0.025, exactly the snap tolerance
scale: cage vertices projected to r 0.950 plus one level-2 subdivision step of shoulder).

SLAB rim - height and overshoot measures (the original's surface ends at the rim, so there is no original
cliff to compare; the fitted defect is a rounded, over-extended shoulder):

| surface | top height, median z_p99 r [2.70, 2.80] | error vs original (0.128) | top-height overshoot mass: % of z >= 0.10 verts at r > 2.83 | shoulder fall radius (first bin z_p99 < 0.114) |
|---|---|---|---|---|
| original | 0.128 | - | 0.41% (rim-spread baseline, 591,271 top-band verts) | n/a (surface ends) |
| iter 2 fitted | 0.123 | -0.005 | 1.10% | 2.988 |
| iter 3 fitted | 0.126 | -0.002 | 0.77% | 2.988 |

Reading: iteration 3's slab top sits at the right height (its z_p99 even peaks at exactly the derived rim
height 0.134 in the r 2.788-2.813 bins, where iter2 sits at 0.124-0.126) and sheds a third of iter2's
over-extended top-height mass - but the shoulder still declines gradually (0.134 -> 0.118 over
r 2.81-2.99) instead of breaking at the rim. The shoulder fall radius saturates the measure (> 2.99) for
both fitted surfaces.

### Gate-by-gate verdicts

| gate | threshold | iter 2 | iter 3 | verdict (iter 3) |
|---|---|---|---|---|
| feature-line completeness (NEW, pre-cage) | every expected edge fitted | would FAIL (2 missing) | all found | **PASS** |
| coverage mean (object) | <= 0.02 | 0.0178 | 0.0178 | PASS |
| coverage p95 (object) | <= 0.05 | 0.0468 | 0.0469 | PASS |
| overshoot mean (object) | <= 0.02 | 0.0220 | 0.0221 | **FAIL** (marginal, unchanged) |
| overshoot p95 (object) | <= 0.08 | 0.0680 | 0.0680 | PASS |
| creased cage edges | <= 25% | 13.88% | 14.61% | PASS |
| feature/render check | slab rim + core top read as edges | FAIL (improved) | FAIL (improved again, see below) | **FAIL** |

Render judgement (`render_fitted3_zoom.png` vs `render_fitted2_zoom.png` vs `render_original2_zoom.png`,
identical cameras): at this camera the iteration 2 and 3 renders are **nearly indistinguishable** - the
slab still presents as a rounded disc from above, its top rim does not catch a readable edge line, and
the core top is still a soft stub. The quantitative profile measures (above) show the rim geometry
genuinely improved; the improvement is below what this render angle and cage resolution can show. By the
spec's own wording - defining edges must be READABLE to a human reviewer - the gate fails.
**Overall: prop 3 would NOT ship under the draft gates** (overshoot mean + feature gate). Fallback stands.

## Revised spec changes (from iteration 3; [NEW] / [CHANGED] against RESULTS2.md's spec)

- Step 3 [CHANGED]: feature detection is now TWO detectors with different physics. Smoothed-normal
  clustering finds lines where the scan has a real normal discontinuity. The radial height profile finds
  lines where a surface ENDS or a height cliff exists even when normals are smeared - and it also gives
  the rim's height directly (z_p99 plateau), which the normal detector cannot. Both detectors' outputs
  are merged into one feature set, each line tagged with its source. A detector disagreement (iter3:
  normals put a "slab rim" at z -0.021, profile puts the top edge at z +0.134) is resolved in favour of
  keeping both lines when they are > 1 voxel apart in parameter space: they are different lines on the
  same edge (mid-height vs top edge).
- Step 3 [NEW]: profile derivation rules that worked, stated for reuse on axis-symmetric objects:
  rim radius from the total-density collapse (>= 50% of interior median bin count) for a surface that
  ends; rim radius from the z_p99 cliff midpoint (last bin dominated by the upper surface / first bin
  dominated by the lower) for a surface that steps down; rim height from the median z_p99 plateau, NEVER
  from a z-mode (the mode finds the densest band, which was the slab's rim side, 0.14 below its top).
  A z_p99 CLIFF in the profile is the support test for a profile rim; density maxima without a cliff are
  surface patches, not rims (13 of 13 such candidates rejected here).
- Step 3 [NEW]: expected-feature lists must be built from the profile, not from memory of the object:
  iteration 1's "core top at H ~1.1" turned out to be a central boss at r <= 0.33, and the real outer
  rim (0.950, 0.773) differs from both prior beliefs. The completeness gate compares against the
  profile-supported feature list.
- Completeness gate [CHANGED]: verdict vocabulary gains "present-but-unidentified" (formwork ring):
  the line is in the snap/crease set, so the gate passes, but the label is recorded as unconfirmed.
- Step 6 [NEW]: report snapped-vertex counts PER LINE, and treat a line that snaps < ~0.5% of cage
  vertices (iter3 profile rims: 63 and 51 of 10,770) as weakly coupled to the cage: its crease effect is
  real but local, and global fit statistics will not move - judge such lines by profile/sharpness
  measures at the rim, not by global distances.
- Error gates [NEW]: rim sharpness measures enter the gate set for axis-symmetric props: cliff position
  error <= 0.02 (iter3 core: +0.025 - would FAIL, correctly flagging the one-bin overshoot), approach
  error <= 0.02 mean abs z_p99 difference vs the original over the approach band (iter3: 0.0125 PASS;
  iter2: 0.0207 marginal FAIL), slab top height error <= 0.005 (iter3: -0.002 PASS; iter2: -0.005
  borderline), top-height overshoot mass <= 2x the original's own rim-spread baseline (iter3: 0.77% vs
  0.82% limit PASS; iter2: 1.10% FAIL). Under this sharper gate set iteration 3 fails on cliff position
  and the render check only - a more precise statement of what is left.
- [NEW] Named next lever, recorded not tried: the remaining rim softness is at cage scale (0.09 voxel,
  one subdivision shoulder ~ one cell). A finer cage near feature lines (or a second snap+crease pass
  after a first subdivision) is the named fix to test before loosening any gate - the same pattern as
  the overshoot-mean gate in iteration 2.

## Honest limits

1. The two profile rims are weakly coupled to the cage (63 and 51 snapped verts). Their measured benefits
   (approach error, top height, overshoot mass) are real but small, and the core cliff moved +0.025 OUT
   in exchange: snapping cage verts onto r 0.950 and creasing there pushes the evaluated surface's
   effective edge outward by about half a cage cell. Net core-rim verdict is genuinely mixed, not a win.
2. The render gate remains a human judgement at two fixed cameras; at the zoom camera the slab rim is
   seen mostly from above, where a rim's sharpness is hardest to read. The quantitative profile measures
   were added precisely because the render alone could not separate iterations 2 and 3 - and they show
   the render's "no visible difference" hides real, if small, geometric differences.
3. The core top is not a plateau: it slopes 0.90 -> 0.77 across its radius. A single rim circle at
   (0.950, 0.773) describes its edge, but the fitted surface must still reproduce the slope; the approach
   error measure covers the outer band only (r 0.80-0.938), not the whole cap.
4. The slab rim's z uncertainty (+/- 0.013) and radius uncertainty (+/- 0.03) are profile-width estimates
   (bin collapse span, plateau scatter), not fit covariances; the (r, z) histogram machinery gives no
   per-point residuals for a profile-derived line. Support counts (verts within 0.06) are reported
   instead: 6,991 (slab) and 20,602 (core).
5. The completeness gate's formwork-ring entry passes on presence, not identification. If either
   candidate circle (1.046 / 1.796) is actually a construction joint, the gate has passed a wrong label;
   only the segmentation stage or a human can settle it.
6. Everything from iterations 1-2 still applies: mask is a geometric stand-in for segmentation; snap
   tolerance is hard at 0.09 and creased loops are not guaranteed closed (closure still not measured);
   renders are Eevee; no held-out photo pixel verification; scene units are uncalibrated COLMAP units.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS3.md` - this file
- `feature_lines3.json` - 13 circles with per-line `source` (smoothed_normals / profile), profile rims
  with derivation rule, uncertainties and support counts, and the completeness-gate record
- `iter3_profile.json` - full radial tables (slab r 2.30-3.05, core r 0.45-1.30), both derivation rules'
  outputs (naive + refined), the 13 rejected other-rim candidates, points-above-z-0.95 check
- `iter3_sharpness.json` - z_p99 profiles and all rim sharpness measures for original / iter2 / iter3
- `fit_stats3.json` - Blender-side numbers (cage, snap per circle, crease, bias, fit stats)
- `prop3_cage.ply` - 401 KB; `prop3_subdivided.ply` - 6.3 MB; `prop3.glb` - 20 MB
- `render_fitted3.png`, `render_fitted3_zoom.png` (Eevee; cameras identical to iterations 1-2;
  originals not re-rendered)
- `iter3_toweronly_local.npy` - tower-only vertices in the prop-local frame (profile input, cached)
- `scripts/iter3_profile.py`, `scripts/iter3_feature_lines.py`, `scripts/iter3_blender.py`,
  `scripts/iter3_sharpness.py`
- On the Mac (`~/splat2world-prop-prototype/`, tmux session `propproto`): `prop3_cage.blend` (447 MB -
  embeds the full crop and the tower-only mesh), `proto_iter3.log`, plus copies of the outputs above
