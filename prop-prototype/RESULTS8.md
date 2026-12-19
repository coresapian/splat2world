# splat2world prop subprocess prototype, TEST B (iteration 8): RESULTS

Date: 2026-11-30 (America/Denver). Ordered by the user: "Run all these tests." This test:
the RESULTS6 final spec fed with a **true segmentation output** instead of a hand-made
crop - the largest single object file in the InstanceRecon smoke segmentation folder,
`object_000.ply`, used **as** the segment: no geometric masking, no hand cleanup, only
what the spec's subprocess itself does. The question that matters is how the spec
behaves when its input is a real segmentation product (partial surfaces, open
boundaries, TSDF artefacts).

**Headline: the largest "object" file in the segmentation folder is not an object.**
`instance_recon.json` identifies instance 0 as the **background** (`is_background:
true`, 442,143 lifted points, seen in 12 of 24 views), and `object_000.ply` is its mesh:
a single open terrain sheet, 43.2 x 17.0 x 5.8 scene units, 14.8% of its edges on an
open boundary, 68% of its faces up-facing. Fed to the spec as instructed, both feature
detectors return essentially nothing (12 smoothed-sharp edges in the whole sheet, no
line clusters, no profile rim), the completeness gate fails, and the run stops before
any cage work - which is the correct outcome, reached by the spec's own machinery with
no human forcing in either direction. **Verdict: FALLBACK in form** (the segment is
returned unchanged, scores recorded in `seg_metadata.json`); the production finding is
that this input should never reach the prop subprocess at all.

## Step 1: the source, inspected before use

Folder: `<DATA_ROOT>/nvme1/splat2world-run/instance-recon/output-smoke/segmentation/`
on the GPU workstation. `object_000.ply` is the largest single file (391,609 bytes). Its PLY layout
differs from the smoke mesh, as the test order warned: **double-precision** vertices
(`property double x/y/z`), **unsigned-int** face indices (`list uchar uint
vertex_indices`), Open3D-written. 8,600 verts / 14,231 faces.

One correction to the test order's premise, found in the data: the order describes this
folder as InstanceRecon *smoke* outputs, and `instance_recon.json` records what the run
actually was - splat = the **full run's** FasterGS output, scene = `work-full`, 24
views, SAM vit_h masks, TSDF `voxel_length` 0.311, `sdf_trunc` 1.246. So the segment
comes from the full scene's reconstruction, in the same COLMAP world frame as the smoke
mesh but at the full run's TSDF resolution. Nothing in the test depends on the smoke
mesh, so the test stands; the provenance is recorded here because it matters for scale
(a 0.311-unit TSDF voxel is coarse next to the tower work's 0.025 profile bins).

## Step 2: what object_000 is - the json verdict and the measured geometry

`instance_recon.json` (20 MB, parsed in full):

- Instance 0: **`is_background: true`**, `lifted_points` 442,143, `views_seen` 12 of 24
  ([0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 20, 21]).
- The json's `objects` list (41 entries, every one non-background) contains **no entry
  for object_000.ply** - the file has no per-object verdict (watertight / edge_manifold)
  at all. The 12 `object_000_part*.ply` files are likewise unlisted. So the folder's
  largest file is also its least-verdicted one; the numbers below were measured here
  (`scripts/testb_analyze.py`) to fill that gap.

Measured on the file itself:

| measure | value | what it says |
|---|---|---|
| extent in scene frame (u, v, h) | 43.2 x 17.0 x 5.8 units | scene-scale, not prop-scale (tower: 5.5 across; truck target: 2.14) |
| face-connected components | 1 (14,231 faces) | one sheet, not fragments |
| unique edges | 23,056 | |
| boundary edges (1 face) | **3,419 = 14.8%** | open sheet; a closed prop measures ~0% |
| non-manifold edges (>2 faces) | 0 | the sheet is at least edge-clean |
| degenerate faces | 0 | |
| up-facing faces (normal . U > 0.5) | **68.1%** | a height-field-like surface |
| down-facing faces (normal . U < -0.5) | 6.3% | almost no underside: nothing is enclosed |

Identification: a ground/slope surface - the terrain swath on the far side of the site
in the survey frame (v 10.2 to 27.2), i.e. the segmentation's background instance,
exactly as the json labels it. The render shows the same thing: a shredded, hole-filled
sheet (`render_seg_original.png`).

## Step 3: the spec pipeline, run as written, segment as-is

Local frame (adaptation, stated): the spec's Step 1 localises via ground plane and
segment centroid; for a sheet there is no object centroid to speak of, so the frame is
the segment's own (u, v, h) bbox - x = u - centre, y = v - centre, z = h - h_min -
exported as `seg_target.ply`. **No masking and no cleanup were applied** (per the test
order); the file's vertices and faces are the input's, only re-framed.

**(i) Smoothed normals** (spec protocol, 25 smoothing iterations, 15-degree threshold).
Raw: **91.72%** of the 19,637 interior edges are >= 15 degrees - TSDF-surface noise at
triangle scale, again confirming why raw detection is prohibited. After smoothing:
**12 edges** >= 15 degrees (0.063%), **0** >= 25 degrees. No clusters form; there is
nothing to fit a line to.

**(ii) Profile.** h_p99 along the long axis (u, 0.5-unit bins): rolling terrain, rising
from -0.74 to a broad +1.2..+1.4 shoulder over ~20 units, then falling to -2.37 at the
sheet's east edge. No plateau/cliff pair belonging to a bounded object; the one large
drop is the boundary of the background patch itself.

**Fitted feature lines: 0.**

## Step 4: completeness gate (spec Step 4) - FAIL, stop

The gate asks for a fitted line for every expected hard edge of the object. Here the
failure is one level deeper than Test A's: **no expected-edge list can be formed**,
because the segment is not a bounded object - it has no roof, no walls, no rim set. And
independently of any list, both detectors produced zero fitted lines, so the gate fails
on measurements alone. Cage, snap + crease, trim, and subdivision were **not run**; the
test order and the spec both prohibit forcing the pipeline past its own gate.

## Gate table (RESULTS6 operative set)

| gate | threshold | Test B | verdict |
|---|---|---|---|
| feature-line completeness (pre-cage) | every expected edge fitted | no edge list formable; 0 fitted lines | **FAIL - STOP** |
| coverage / overshoot | <= 0.02/0.05, <= 0.02/0.08 | not reached | - |
| creased cage edges | <= 25% | not reached (no cage) | - |
| rim gates | <= 0.02 etc. | not reached (no rim) | - |
| render/feature check | advisory (per the user, 2026-11-30) | shredded open sheet; advisory only, no measured gate reached | recorded |

**Overall verdict: FALLBACK in form** - the subprocess returns the segment unchanged
(`seg_target.ply`) with the failed scores in `seg_metadata.json`. But the honest
production statement is stronger than the fallback label: **the background instance
must be filtered before the prop subprocess is invoked.** `instance_recon.json` already
carries the flag (`is_background`); a caller that picks files by size will pick the
background first every time, because background is most of the scene.

## What this test establishes about the spec

1. **The refusal is cheap and total.** Both detectors plus the completeness gate run in
   seconds on a segment this size and produce an unambiguous zero - no partial fit, no
   plausible-looking cage built on terrain. A spec that fails this way on a wrong input
   is behaving the way iterations 1-6 designed it to.
2. **Open boundaries are visible before any fitting.** 14.8% boundary edges is a
   one-line measurement that separates this input from every prop the prototype has
   shipped (the tower and truck targets are closed surfaces from a fused mesh). It is a
   candidate pre-gate for production: a segment with a large open boundary is a partial
   surface, and the spec's cage step (voxel remesh of a closed-ish target, shrinkwrap
   onto it) has never been validated on one. This run does **not** validate it - the
   completeness gate stopped the run first, on this input. Whether an open-but-real
   prop (a genuine object segment with 15% boundary edges and real edges to find)
   passes completeness and then behaves in the cage is still untested; no such segment
   was available in this folder's verdict list to substitute without breaking the
   test's own rule (largest file, as-is).
3. **File size is not an object signal in a segmentation product.** The largest file
   was the background; the largest *verdicted* object in the json list is
   object_005.ply (3,704 verts). Any production caller must select by the json's
   instance records, not by the folder listing.

## Honest limits

1. This test's input turned out to be degenerate (background, not a prop), so it
   measures the spec's input hygiene, not its fit quality on segmentation products.
   The fit-quality question for a true object segment remains open - see point 2 above.
2. The InstanceRecon folder's objects were produced from the full run at TSDF voxel
   0.311 - coarser than every mesh the spec has been measured on. Detector behaviour
   (smoothed-sharp share 0.063% here vs 0.51% tower / 1.37% truck) is entangled with
   that resolution; a finer segmentation product could present differently.
3. Boundary-edge share was measured on the file as written by Open3D; TSDF closure (the
   json's stated completion method) is supposed to close surfaces, and 14.8% says it
   did not close this one - recorded as measured, not explained further.
4. Renders are Eevee, two cameras, of the segment alone; there is no fitted half of the
   pair because the gate stopped the run. Uncalibrated COLMAP units throughout.

## Files

In this folder (`~/workspace/splat2world-prop-prototype/` on the VM):

- `RESULTS8.md` - this file
- `seg_metadata.json` - gate record and deliverables (status FALLBACK)
- `seg_target.ply` - the segment as-is in its bbox local frame (0.29 MB)
- `render_seg_original.png`, `render_seg_original_zoom.png` - Eevee renders of the
  segment, two cameras (no fitted counterpart exists)
- `scripts/testb_analyze.py`, `scripts/test_renders.py`
- On the GPU workstation: the source folder (untouched) plus
  `<DATA_ROOT>/nvme1/splat2world-run/prop-prototype/seg_target.ply`
- On the Mac (`<LOCAL_FOLDER>/`, tmux session `propproto`):
  `proto_test_renders.log` and copies of the renders
