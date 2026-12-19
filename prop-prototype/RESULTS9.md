# splat2world prop subprocess prototype, TEST C (iteration 9): RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user as the follow-on to Test B: run the
same segmentation-source test on `object_005.ply`, the file RESULTS8 identified as the
largest object carrying an actual verdict in `instance_recon.json`. Same rules as
Test B: the RESULTS6 final spec fed with a **true segmentation output**, the file used
**as** the segment - no geometric masking, no hand cleanup, only what the spec's
subprocess itself does.

**Headline: the largest *verdicted* object in the segmentation folder is also not a
prop.** `instance_recon.json` gives instance 5 a clean non-background record
(`is_background: false`, assignment fraction 1.0, seen in 10 of 24 views), but the mesh
itself is an open, crumpled surface patch 25.2 x 15.2 x 5.4 scene units - rough terrain
or vegetation canopy on the far side of the site, not a bounded object. Measured here:
18.0% of its edges on an open boundary, 60.7% of its faces up-facing, a rolling-slope
height profile with no plateau or cliff anywhere. Both spec detectors return
essentially nothing (5 smoothed-sharp edges in the whole patch, all isolated
singletons, no clusters, no fitted lines), the completeness gate fails, and the run
stops before any cage work. **Verdict: FALLBACK** - the segment is returned unchanged
(`seg5_target.ply`), scores recorded in `seg5_metadata.json`.

## Step 1: the source, inspected before use

Folder: `<DATA_ROOT>/nvme1/splat2world-run/instance-recon/output-smoke/segmentation/`
on the GPU workstation. `object_005.ply` (165,567 bytes) has the same PLY layout as Test B's file:
**double-precision** vertices (`property double x/y/z`), **unsigned-int** face indices
(`list uchar uint vertex_indices`), Open3D-written. 3,704 verts / 5,882 faces, matching
the json's counts exactly. Provenance is the same as recorded in RESULTS8: this folder
was built from the **full run's** FasterGS splat and `work-full` scene (24 views, SAM
vit_h masks, TSDF `voxel_length` 0.311, `sdf_trunc` 1.246), not from the smoke mesh.
Nothing in the test depends on the smoke mesh; the coarse 0.311 voxel is recorded as a
limit below, as it was in Test B.

## Step 2: what object_005 is - the json verdict and the measured geometry

`instance_recon.json` (parsed in full; the entry verified here before any use):

- Instance 5: **`is_background: false`**, volume 1, `lifted_points` 77,258,
  `views_seen` 10 of 24 ([11, 12, 13, 17, 18, 19, 20, 21, 22, 23] - one contiguous
  arc of the orbit).
- The `objects` list entry for `object_005.ply` is present and complete:
  `assignment_fraction` 1.0, `vertex_count` 3,704, `face_count` 5,882,
  **`watertight: false`**, **`edge_manifold: true`**.
- It is the largest entry in the `objects` list (41 entries, all non-background) by
  vertex count - verified by sorting the list here, not carried on trust from
  RESULTS8. The next largest are object_009 (3,205) and object_021 (2,262).
- One further fact from the same sort: **none of the 41 verdicted objects is
  watertight.** Every segmentation product in this run is an open surface.

Measured on the file itself (`scripts/testc_analyze.py`):

| measure | value | what it says |
|---|---|---|
| extent in scene frame (u, v, h) | 25.24 x 15.15 x 5.43 units | scene-scale, not prop-scale (tower: 5.5 across; truck target: 2.14) |
| centre offset from tower centre | du -18.67, dv +17.07 | the far side of the site, ~25 units from the tower |
| face-connected components | 1 (5,882 faces) | one patch, not fragments |
| unique edges | 9,694 | |
| boundary edges (1 face) | **1,742 = 18.0%** | open sheet - higher than Test B's background sheet (14.8%); a closed prop measures ~0% |
| non-manifold edges (>2 faces) | 0 | edge-clean, matching the json's `edge_manifold: true` |
| degenerate faces | 0 | |
| up-facing faces (normal . U > 0.5) | **60.7%** | a height-field-like surface |
| down-facing faces (normal . U < -0.5) | 11.4% | almost no underside: nothing is enclosed |

Identification: a rough surface patch on the far side of the site - terrain slope or
tree canopy. The evidence is the extent (an order of magnitude larger than any prop in
this scene), the height-field character (60.7% up-facing, 11.4% down), the 5.4 units of
smooth height variation across the patch, and the render: a shredded, crumpled sheet
with holes and jagged edges throughout (`render_seg5_original_zoom.png`). The one
contiguous arc of views that saw it (10 of 24) is consistent with a surface on one
side of the orbit. Unlike Test B's instance 0, nothing in the json calls this
background - InstanceRecon emitted it as an object, and by every geometric measure
that matters to the prop subprocess, it is a surface, not an object.

## Step 3: the spec pipeline, run as written, segment as-is

Local frame (same adaptation as RESULTS8, stated): the segment's own (u, v, h) bbox -
x = u - centre, y = v - centre, z = h - h_min - exported as `seg5_target.ply`. **No
masking and no cleanup were applied**; the file's vertices and faces are the input's,
only re-framed.

**(i) Smoothed normals** (spec protocol, 25 smoothing iterations, 15-degree
threshold). Raw: **93.87%** of the 7,952 interior edges are >= 15 degrees (86.78% are
>= 25 degrees) - the crumpled surface is noise at triangle scale, again confirming why
raw detection is prohibited. After smoothing: **5 edges** >= 15 degrees (0.065%),
**0** >= 25 degrees. The 5 sharp-edge midpoints are isolated singletons scattered
across the patch; clustering (Test A's machinery, 0.06 grid) yields 5 one-point
clusters. There is nothing to fit a line to.

**(ii) Profile.** z_p99 along both horizontal axes (0.1-unit bins): a smooth rolling
slope, rising from ~1.2 to ~5.3 across ~15 units of extent, noisy at the +-0.5 level
and holey (many bins hold fewer than 5 points - the sheet is sparse as well as open).
No plateau/cliff pair belonging to a bounded object on either axis. The top band
(z >= 0.9 z_max, 144 points) has radius mean 7.98, standard deviation 1.71 - not a
circle, not a rim.

**Fitted feature lines: 0.**

## Step 4: completeness gate (spec Step 4) - FAIL, stop

As in Test B, the failure is one level deeper than Test A's: **no expected-edge list
can be formed**, because the segment is not a bounded object - it has no roof, no
walls, no rim set. And independently of any list, both detectors produced zero fitted
lines, so the gate fails on measurements alone. Cage, snap + crease, trim, and
subdivision were **not run**; the test order and the spec both prohibit forcing the
pipeline past its own gate.

## Gate table (RESULTS6 operative set)

| gate | threshold | Test C | verdict |
|---|---|---|---|
| feature-line completeness (pre-cage) | every expected edge fitted | no edge list formable; 0 fitted lines | **FAIL - STOP** |
| coverage / overshoot | <= 0.02/0.05, <= 0.02/0.08 | not reached | - |
| creased cage edges | <= 25% | not reached (no cage) | - |
| rim gates | <= 0.02 etc. | not reached (no rim) | - |
| render/feature check | advisory (per the user, 2026-11-30) | shredded crumpled sheet; advisory only, no measured gate reached | recorded |

**Overall verdict: FALLBACK** - the subprocess returns the segment unchanged
(`seg5_target.ply`) with the failed scores in `seg5_metadata.json`.

## What this test establishes about the spec

1. **Test B's escape hatch is closed.** Test B's input was degenerate (the background
   instance), so its stop could be read as "wrong file." This test used the file the
   record itself nominated - the largest object with a real verdict, non-background,
   assignment fraction 1.0 - and the spec stopped it on the same measurements. The
   refusal is a property of the segmentation product, not of file selection.
2. **The `is_background` flag is not a prop filter.** Test B showed file size is not
   an object signal; this test shows the flag is not sufficient either. Instance 5 is
   non-background and still a surface patch. A production caller needs a boundedness
   test before the prop subprocess: boundary-edge share (18.0% here, 14.8% for the
   background sheet, ~0% for a closed prop), extent against a prop-scale bound, or an
   enclosed-volume check. All three are one-line measurements on the segment file;
   none is currently in the spec's input contract, and this run is the evidence for
   adding one.
3. **No watertight objects exist in this segmentation run at all.** All 41 verdicted
   objects are open surfaces (`watertight: false` across the list). The spec's cage
   step has only ever been validated on closed targets from a fused mesh (tower,
   truck). Whether an open-but-genuine prop segment - a real object with, say, 15%
   boundary edges and real edges to find - passes completeness and then behaves in the
   cage remains untested after three segmentation tests, because this InstanceRecon
   run produced no bounded object to test with. That is now a finding about the
   segmentation stage, not about the spec: on this scene, InstanceRecon's output is
   surface patches, all the way down.
4. **The refusal stays cheap and total.** Detectors plus gate run in seconds and
   produce an unambiguous zero - the same behaviour as Test B, on a better-chosen
   input.

## Honest limits

1. Three segmentation tests (B, C, and the object_000 parts by extension) have now
   measured the spec's input hygiene, not its fit quality on segmentation products.
   The fit-quality question for a true bounded object segment is still open, and this
   run could not close it: the nominated input was not a bounded object.
2. The identification "terrain slope or tree canopy" rests on geometry and the render,
   not on colour or a camera projection (the segment carries no colour, and no
   projection check was run for this patch). The gate outcome does not depend on
   which of the two it is - both are surfaces, not props.
3. The InstanceRecon folder's objects were produced from the full run at TSDF voxel
   0.311 - coarser than every mesh the spec has been measured on. Detector behaviour
   (smoothed-sharp share 0.065% here, 0.063% for the background sheet, vs 0.51% tower
   / 1.37% truck) is entangled with that resolution and with the crumpled,
   vegetation-like character of these patches; a finer segmentation product, or one
   run on a scene with large manufactured objects, could present differently.
4. Boundary-edge share was measured on the file as written by Open3D; the json's
   stated completion method (TSDF closure) is supposed to close surfaces, and 18.0%
   says it did not close this one - recorded as measured, not explained further. The
   same holds for all 41 objects (see point 3 above).
5. Renders are Eevee, two cameras, of the segment alone; there is no fitted half of
   the pair because the gate stopped the run. Uncalibrated COLMAP units throughout.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS9.md` - this file
- `seg5_metadata.json` - gate record and deliverables (status FALLBACK)
- `seg5_target.ply` - the segment as-is in its bbox local frame (0.12 MB)
- `render_seg5_original.png`, `render_seg5_original_zoom.png` - Eevee renders of the
  segment, two cameras (no fitted counterpart exists)
- `scripts/testc_analyze.py`, `scripts/testc_renders.py`
- On the GPU workstation: the source folder (untouched) plus
  `<DATA_ROOT>/nvme1/splat2world-run/prop-prototype/seg5_target.ply`
- On the Mac (`<LOCAL_FOLDER>/`, tmux session `propproto`):
  `proto_testc_renders.log` and copies of the renders
