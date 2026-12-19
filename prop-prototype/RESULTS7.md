# splat2world prop subprocess prototype, TEST A (iteration 7): RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Run all these tests" - the follow-on
tests named at the close of iteration 6. This test: a **second object** and a
**non-round object** combined - the white box truck parked on the dirt road east of the
tower - run through the FINAL SPEC of RESULTS6 **without the circles machinery**: feature
detection by smoothed normals plus profile analysis along the object's long axis,
completeness gate before any cage work, judgement on the RESULTS6 measured gate set as
adapted below.

**Headline: the run stops at the completeness gate, and that is the measured result.**
The truck exists in the smoke mesh as one connected object and was cropped as one, but
the reconstruction has melted it: its roof is a plateau 0.50 units above the road with
every edge rolled over 0.35 to 0.85 units. The smoothed-normal detector finds no line
(the one sharp cluster is a curved shoulder band, residual 0.137 against the tower
circles' 0.028-0.036), and the profile detector finds no cliff anywhere along the long
axis. Zero of the four expected edge groups has a fitted line. Under spec Step 4 that is
a stop, not a surprise to be discovered later: **no cage was built. Verdict: FALLBACK** -
the cleaned raw segment (`truck_target.ply`) is the deliverable, with the failed gate
recorded in `truck_metadata.json`.

## Step 1: locating the truck (survey + camera projection)

Same frame as the tower work (E1, E2, U from `scripts/crop.py`; height h = U.p + 2.6369;
tower centre at (u, v) = (0.04, 1.32)). A 0.25-unit (u, v) grid over the whole smoke mesh
(19,301,077 verts) recorded per-cell max height. Height alone does not separate objects
on this sloping site, so candidates were verified by projection into frame_000075 (the
frame copied as `frames/f075.jpg`; COLMAP poses from
`work-smoke/sparse-txt-undistorted/images.txt`, f = 2845.0671, image 3775x2123). The
truck occupies pixel box x 3400-3650, y 555-765 in that frame. Two flat patches project
inside it: patch B (u 2.8, v -4.6, h -0.42) -> pixel (3426, 605), depth 8.3; patch C
(u 3.9, v -6.7, h -0.98) -> pixel (3565, 588), depth 10.1. The truck's long axis in the
(u, v) plane runs B->C, direction (0.46, -0.89). Crop box in that local frame
(s along axis, w across, h): s [-2.0, 2.0], w [-1.2, 1.2], h [-2.7, 0.15] around centre
(u 3.35, v -5.65): **140,678 verts / 281,546 faces** (`scripts/crop_truck.py`).

## Step 2: object-only target (geometric stand-in, as in iterations 1-6)

Ground rule in the local frame: per-cell (0.1 units) 10th-percentile height as ground,
keep vertices more than 0.10 above it, keep faces with all vertices kept, take the
largest face-connected component (`scripts/truck_target.py`). Result: **23,876 verts /
47,296 faces**, bbox s [-1.854, 0.286], w [-0.362, 0.328], z [0.056, 0.547] (z = h + 0.90,
so local road level is z ~ 0). The kept faces split into components of 47,296 / 14,046 /
7,097 faces: the main component is the truck body; the others are its melted front slope
detached by the mask and neighbouring material. So the truck **is** croppable as one
object - the escape condition in the test order ("too fragmentary to crop as one object")
does not apply, and no substitute object was run as the primary target. What the crop
shows instead is a shape problem, measured next.

## Step 3: what the reconstruction did to the truck (the coverage evidence)

- Roof plateau at z ~ 0.50 (z_p99 0.47-0.54 over s [-1.7, -1.0]) over a body 2.14 long
  and 0.69 wide: the plateau stands only 0.50 above the road.
- Centreline profile (z_p99, 0.025 bins, `scripts/detect_truck.py`): from the plateau
  the top declines **smoothly and monotonically** - 0.41 at s = -0.60, 0.30 at -0.25,
  0.22 at 0.00, 0.11 at +0.20. There is no cab step and no rear face. The front
  transition's 90%-to-10% width is **~0.85 units**; the side roll (cross-sections) is
  **~0.35 units** wide; the rear rise is ~0.2 units and partial. Every hard edge of the
  real vehicle is rounded over 7 to 34 profile bins.
- The fallback render shows the same thing from the camera: a melted mound with a
  visible tear mid-body and a dangling flap underneath (`render_truck_original_zoom.png`).

## Step 4: feature detection, both spec detectors, no circles

**(i) Smoothed normals** (spec protocol: face normals, 25 iterations of adjacency
averaging, 15-degree threshold). Raw face angles first, for scale: **93.61%** of the
target's 70,035 interior edges are >= 15 degrees raw (the tower mesh measured 28.5%) -
this small-object surface is far noisier at triangle scale, which is exactly why the
spec prohibits raw detection. After smoothing: **1.369%** of edges >= 15 degrees
(959 edges; tower: 0.51%). Their midpoints form **one** cluster of 945 points: length
1.53 along direction (-0.945, -0.328, 0.009), centred at (-1.136, 0.033, 0.376) - below
the roof plateau, on its shoulder. As a line fit it fails on its own numbers: residual
RMS **0.137** and eigenvalues [0.0055, 0.0133, 0.1421] - the second eigenvalue is not
small, so the cluster is a curved band (the roof's rounded shoulder), not a line. The
tower's accepted circles carried residual medians of 0.028-0.036.

**(ii) Profile along the long axis.** The z_p99 profile in Step 3 contains **no cliff**:
no bin-to-bin drop above 0.03 anywhere along the body, and no plateau/cliff pair. Under
spec Step 3(ii), profile candidates with no height drop are rejected; here there is not
even a candidate. Cross-profiles (z vs w) show the same smooth roll on both sides.

**Fitted feature lines: 0.**

## Step 5: completeness gate (spec Step 4) - FAIL, stop

Expected hard edges for a box truck, stated before judging the detectors:

| expected edge group | fitted line? | evidence |
|---|---|---|
| box roof side edges (2 lines along s) | NO | one curved shoulder band, residual 0.137; no straight cluster on either side |
| box roof rear edge (across w) | NO | rear rise is 0.11 over ~0.2 units in the profile; no cluster |
| box-to-cab transition | NO | profile is a single smooth ramp, 90-to-10 over ~0.85 units; no step exists in the mesh |
| cab roof edges | NO | no cab plateau exists in the profile at all |

**Completeness: FAIL (0 of 4 groups).** Per the spec, an expected edge with no fitted
line is a stop. Cage construction, snap + crease, trim assessment, and subdivision were
**not run** - running them past the gate would be forcing the pipeline past its own
stop, which the spec and the test order both prohibit.

## Gate table (RESULTS6 operative set, adapted as stated)

| gate | threshold | Test A | verdict |
|---|---|---|---|
| feature-line completeness (pre-cage) | every expected edge fitted | 0 of 4 groups | **FAIL - STOP** |
| coverage mean / p95 | <= 0.02 / <= 0.05 | not reached | - |
| overshoot mean / p95 | <= 0.02 / <= 0.08 | not reached | - |
| creased cage edges | <= 25% | not reached (no cage) | - |
| rim position / approach / top height | <= 0.02 / <= 0.02 / <= 0.005 | not reached (no fitted rim) | - |
| render/feature check | advisory (per the user, 2026-11-30) | mound with a tear; advisory only, no measured gate was reached, so the advisory rule does not soften the verdict | recorded |

**Adaptations, stated per the test order.** (1) Feature lines are straight line
segments, not circles - the object has no rotational symmetry; the detectors, thresholds
and smoothing protocol are unchanged. (2) The object-only mask is a height-above-local-
ground rule in the truck's local frame instead of the tower's radial rule; it carries the
same prototype stand-in status the spec records for geometric masks. (3) Rim gates are
stated as "not reached" rather than adapted to a melted edge: inventing a rim position
for a surface with no cliff would fake the measurement the gate exists to make.
(4) The render pair shows the fallback segment only, because no fitted mesh exists;
cameras are object-framed (the tower's fixed cameras do not cover this object).

**Overall verdict: FALLBACK.** The subprocess returns the cleaned raw segment
(`truck_target.ply`, 23,876 verts / 47,296 faces) with the failed completeness scores in
`truck_metadata.json`. The spec behaved as designed: the same gate that stopped
iteration 2's tower build (before the profile detector was added) stops this object,
earlier and more cheaply, because here **neither** detector finds anything - the tower's
rounded rims still had profile cliffs; the truck's do not.

## Supplementary check: the red electrical cabinet

The test order names the red electrical cabinet (frame_000075, pixel ~(1170, 935)) as
the substitute if the truck truly fails. The truck did not fail the crop test, so the
cabinet was checked as a supplement, not run as a replacement. Projection places it at
(u ~ 3.4, v ~ 1.85). A crop there (u [2.2, 4.6], v [1.0, 2.6], h [-1.6, 0.2]; 274,603
verts) shows, at the projected location, a smooth bank: surface height falls from 0.68
to 0.0 across 0.9 units with no compact bump, no vertical face, and no separable
above-ground component near the centre (the two largest components are terrain sheets
at the crop's east edge, z up to 1.03). **The cabinet is not recoverable as an object in
the smoke mesh at all** - it is below this mesh's melt scale (~0.35 units, the truck's
side-roll width). Recorded as a coverage finding; no pipeline run was attempted on it.

## Honest limits

1. One object, one scene, the smoke mesh - the same evidence base limit as iterations
   1-6. What this test establishes is narrower and stronger than a fit quality number:
   on this mesh, a vehicle-scale prop's edges are rounded over 0.35-0.85 units, an order
   of magnitude beyond the 0.025 cage cell the spec's resolution rule would pick, so the
   completeness gate is the correct and only verdict available.
2. The completeness expectation list (4 edge groups) is my statement of what a box truck
   must show; it is recorded above in full so the FAIL can be re-judged against it. The
   profile and cluster numbers do not depend on that list - both detectors returned
   nothing fittable under any expectation.
3. The ground mask threshold (+0.10) cut the truck's front slope into a separate
   component; a lower threshold would attach more melted slope to the target. That
   changes the target's outline, not the detection outcome: the slope is smooth at
   every threshold.
4. Cage cell size was never chosen, because the gate precedes the cage in the spec. For
   the record, the measured transition widths (0.35-0.85) would have demanded a cell of
   0.35 or coarser by the spec's resolution rule - at which point the "prop" would be a
   handful of cells and the exercise meaningless. The gate exists precisely to say so.
5. Eevee renders, no Cycles, no held-out photo verification; uncalibrated COLMAP units;
   the truck's identification rests on camera projection into frame_000075 (two patches
   inside the vehicle's pixel box), not on colour (the mesh carries no colour).

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS7.md` - this file
- `truck_metadata.json` - gate record and deliverables (status FALLBACK)
- `truck_target.ply` - the fallback segment, prop-local frame (0.9 MB)
- `render_truck_original.png`, `render_truck_original_zoom.png` - Eevee renders of the
  fallback segment, two cameras (no fitted counterpart exists)
- `scripts/crop_truck.py`, `scripts/truck_target.py`, `scripts/detect_truck.py`,
  `scripts/crop_generic.py` (cabinet check), `scripts/test_renders.py`
- On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/prop-prototype/`): `truck_crop.ply`
  (world coords), `truck_region.ply`, `truck_crop_local.ply`, `cabinet_crop_local.ply`,
  `cabinet_target.ply` (largest-component by-product of the cabinet check, a terrain
  sheet - not the cabinet)
- On the Mac (`<LOCAL_FOLDER>/`, tmux session `propproto`):
  `proto_test_renders.log` and copies of the renders
