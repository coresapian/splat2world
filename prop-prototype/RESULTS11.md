# splat2world: TSDF voxel scoping landed + full mesh rebuilt + tower prop retest (RESULTS11)

Date: 2026-12-01 (America/Denver). Ordered by the user (button pick, 2026-12-01):
"Land the fix and scope the voxel size to the subject, then rerun" - the two
loose ends RESULTS10 left: (1) `tsdf_mesh.py` as shipped crashes on pycolmap's
3x4 view matrix and only the GPU workstation working copy carried the fix; (2) the mesh
stage derived its TSDF voxel from the whole-splat extent (159.468 / 512 =
0.311), leaving the tower ~18 voxels across with no edges to fit.

Three parts: the repo fixes (branch `tsdf-voxel-scope`, commit **a4ba6a1**),
the rebuild, and this prop retest. Headlines: both fixes are landed, tested,
and pushed; the rebuilt mesh resolves the tower with **553,800 target
vertices** (RESULTS10: 638) and real edge structure (17,728 smoothed sharp
edges; RESULTS10: 0); the prop test still **stops at the completeness gate,
0 of 6, verdict FALLBACK** - but for new, measured reasons that are not
resolution: the subject box clips the slab rim and the pit, the core cap
fused as a separate component and falls outside the target, and the
clustering support thresholds were calibrated at smoke-mesh density. No gate
was loosened, no cage was built.

---

## Part 1: the repo fixes (branch tsdf-voxel-scope, base instance-recon)

**Base choice.** `tsdf_mesh.py` is byte-identical on `main` and on
`instance-recon`; the branch was cut from `instance-recon` (d28f0bf) because
that branch carries `instance_recon.py`, whose `robust_extent` and view-matrix
padding are the reference implementations this change is grounded in, plus
its tests. Worktree: `<HOME>/clones/splat2world-tsdf-voxel-scope`.

**(a) View-matrix fix.** `_cameras` now routes the pycolmap matrix through a
new `_as_view_matrix` helper: a 3x4 matrix is padded into an identity 4x4
(the identical approach `instance_recon.py` already carries, and the same fix
RESULTS10 patched into the GPU workstation copy), a 4x4 passes through, anything else
raises. The TSDF extrinsic assignment slices `[:3, :4]`, as the GPU workstation patch
did. No shared helper existed to reuse: the two stage scripts are standalone
by design and `instance_recon.py` inlines its own padding, so `tsdf_mesh.py`
gained the equivalent helper in its own file.

**(b) Subject-scoped voxel derivation.** Measured first, on this scene's
splat and cameras (fastergs-env, the GPU workstation):

| derivation | extent | voxel (extent / 512) |
|---|---|---|
| raw whole-splat extent (old rule) | 159.468 | 0.31146 |
| `robust_extent` (instance_recon's rule: centres exact, means 1-99 pct, opacity-filtered) | 109.153 | 0.21319 |
| COLMAP sparse points 1-99 pct | 62.53 | 0.12213 |
| subject core (landed rule, below) | **7.654** | **0.01495** |

`robust_extent` alone is not tight enough on this scene, as suspected:
terrain fills its percentiles. The landed rule (`subject_extent` in
`tsdf_mesh.py`): the focal point is the least-squares convergence point of
the camera forward rays (here [0.101, 0.038, 2.488]; cameras ring it at
2.18-6.35 units); the subject core is the **inner half** of the finite,
opacity-filtered splat means by distance to that point (median distance
4.51; 52.6% of reliable Gaussians sit within 5 units of the focal point);
the subject box is the core's per-axis 1st-99th percentile range, the same
robust percentile idiom as `robust_extent`. Extent = the box's largest side.

Behaviour, all recorded in the stage's JSON record: an explicit
`--voxel-length` above 0 always wins and integrates without restriction
(unchanged old behaviour); `--extent-mode scene` restores the old
whole-extent derivation with unrestricted fusion; the default auto mode is
now `subject`, which also restricts fusion to depth samples whose
back-projected point falls inside the subject box (expanded by the
truncation distance, so boundary surfaces keep their full truncation band).
Without the restriction, a 0.015 voxel spent on 159 units of terrain is not
a viable fusion; the restriction is what makes the fine voxel spendable.
Orchestrator comments and the USAGE / SETUP / METADATA lines that stated the
old rule were updated to match; `build_tsdf_command` is unchanged (it passes
`--voxel-length 0`, which now derives by subject).

**Tests.** New `tests/test_tsdf_mesh.py`, 10 tests in the repo's unittest
idiom: 3x4 padding, 4x4 passthrough, bad-shape rejection, focal-point
convergence, subject box hugging a synthetic subject inside terrain,
low-opacity outliers not widening the box, and the four
`resolve_voxel_length` rules (explicit wins in both modes, scene mode,
subject mode, unknown mode raises). The numpy-dependent tests carry the
repo's existing broken-numpy guard (the Mac's numpy is a namespace package
without `array`; the guarded tests skip there and run for real on the GPU workstation).

- Mac, full suite: **204 tests, OK (12 skipped)**. Baseline on the base
  branch before any change: 194 tests, OK (6 skipped). The +10 are the new
  file; the +6 skips are its numpy-dependent tests skipping on the Mac.
- the GPU workstation, new file with fastergs-env's working numpy: **10 tests, OK** -
  every test runs for real there, none skipped.

Committed and pushed via the GUI tmux route, remote-verified:
`a4ba6a1d9b0dc16b0f057af5ad258b8749e82e30 refs/heads/tsdf-voxel-scope`.
Main untouched.

## Part 2: the rebuild (the GPU workstation, tmux `tsdf-scoped`)

GPU was free when checked (no running job to wait for or disturb). Driver
`code/run_tsdf_scoped.py`, the RESULTS10 driver shape (orchestrator
`build_tsdf_command` -> stage -> export -> `clean_mesh_file`), with the
stage script pointed at the branch copy
(`splat2world-run/tsdf-voxel-scope/tsdf_mesh.py`) and the same two recorded
path substitutions (`--splat` at the NeRFICG output, `--scene` at
`scene-undistorted`). Outputs uniquely named; the RESULTS10 mesh was not
overwritten (its timestamp is unchanged).

| | vertices | faces |
|---|---|---|
| fused (`output-full/geometry/high_quality_mesh_scoped.ply`) | 1,075,404 | 1,851,701 |
| after Phase 7 cleanup (`high_quality_mesh_scoped_clean.ply`) | 837,141 | 1,555,676 |

Fusion record: 153 views; voxel length **0.0149487** (subject extent
7.6538 / 512), truncation 0.05979; subject box world min
[-3.764, -2.265, 1.415], max [3.889, 3.177, 4.706]; the subject restriction
masked 201,448,846 otherwise-valid pixels (65.7% of all pixels; total masked
203,333,961 of 306,773,568). Cleanup (Config defaults, as RESULTS10):
components 27,381 -> **2**. Stage wall time 204.0 s (RESULTS10: 12.3 s at
voxel 0.311), cleanup 1.5 s, driver wall 205.5 s. One deviation from the
RESULTS10 driver: cleanup ran on the `_clean` copy so the raw scoped export
stays intact, where RESULTS10 cleaned its export in place.

## Part 3: the prop retest on the cleaned scoped mesh (RESULTS6 spec)

Method identical to RESULTS10: the RESULTS10 local frame reused unchanged
(same sparse model and cameras; ground RANSAC 66,125 of 106,056 inliers,
look-at median ray miss 0.357), same crop cylinder (local r <= 3.4,
z in [-1.7, 1.35]) via `full2_crop.py` (RESULTS10's `full_crop.py` with the
source pointed at the scoped cleaned mesh), target = largest connected
component of the crop, both detectors unmodified via `full2_detect.py`
(RESULTS10's `full_detect.py`, renamed outputs).

**Crop and target.**

| | prop 6 (smoke mesh) | RESULTS10 (unscoped TSDF) | this run (scoped TSDF) |
|---|---|---|---|
| scene mesh verts | 19,301,077 | 67,460 | 837,141 |
| tower crop verts / faces | 3,804,371 / 7,638,004 | 638 / 1,181 | 605,221 / 1,159,296 |
| tower-only target verts | 3,516,258 | 638 | 553,800 |
| target mean edge length | ~0.02 | 0.2946 | 0.0142 |
| target z range | full tower + pit | [-0.459, +1.072] | [-0.428, +0.743] |

**Detector (i), smoothed normals** (k = 25 per the prototype rule at this
mean edge length):

| | smoke target | RESULTS10 target | this target |
|---|---|---|---|
| interior edges | ~11.45M | 1,725 | 1,558,724 |
| smoothed angles >= 15 deg | 0.51% | 0.0% (0 edges) | **1.137% (17,728 edges)** |
| peak bins >= 300 / clusters | yes | 0 | **0 (largest bin 214)** |
| circles fitted | 11 (+2 profile = 13) | 0 | **0** |

Sharp edges exist now, in quantity. They do not concentrate the way the
smoke mesh's did: the largest (z, r) histogram cell holds 214 sharp
midpoints against the acceptance rule's 300, and the top cells are scattered
(r 3.075 / z -0.075; r 2.975 / z 0.425; r 1.025 / z 0.175; the formwork cells
at r 2.325-2.375 / z 0.275 with 167). The acceptance thresholds were
calibrated on a 3.5M-vertex target with ~30,000 profile counts per bin; at
554k target vertices the same rim spreads thinner over the same cells.

**Detector (ii), radial height profile** (0.025 bins, iter3 rules
unmodified): slab plateau z-mode 0.030 on 17,838 (the annulus's dominant
surface near ground level, the same reading the smoke profile gives at
-0.01); the slab radial table's top band is the formwork ring, ~1,000 verts
per bin at z ~0.65 for r 2.30-2.64. The refined slab rim rule **saturates
again**: interior median bin count 7,303, every bin out to the crop edge
clears 50% of it, so the rule returns r 3.05 (the table edge, not a rim),
the same mechanical failure RESULTS10 recorded, now at full density. Core:
z-mode 0.51; the refined cliff rule finds a real cliff, z_p99 **0.539 ->
0.296 (step 0.243)** across r 0.663-0.688 - against the smoke core's cliff
of 0.678 at r 0.950 and RESULTS10's 0.047 dome slope at r 1.026.

**Two diagnostics** (`full2_diag.py`, run because the landmarks did not
line up):

1. **The subject box clips the subject.** The box is axis-aligned in world
   coordinates; the tower's local frame is tilted against it. The slab rim
   circle (r 2.80, z 0.13, local) is only **91.0% inside** the box expanded
   by the truncation distance: the world y low face and the world z faces
   cut it (2,901 crop verts sit within one truncation distance of the y-lo
   face, 2,771 of z-lo, 2,373 of z-hi). The core top circle is 100% inside.
   Below the slab, everything under local z -0.43 is outside the fused
   region: the pit and the base ring, which the crop cylinder reaches to
   -1.7, are simply not in this mesh.
2. **The core cap is a separate component.** The crop has 164 components.
   Rank 0 is the target (553,800 verts, z max 0.743). Rank 1 is 45,733
   verts at r <= 0.99, z 0.27-1.19, z_p99 1.16: the core's upper part,
   disconnected from the main component at the core neck. The spec's
   target stand-in (largest component, the rule both full-mesh tests
   used) excludes it, which is why the target has 0 points above z 0.95
   while the crop reaches z 1.194. At voxel 0.311 the tower fused as one
   blob; at 0.015 the weakly observed neck parted. The smoke crop, for
   comparison, was a single component.

**Completeness gate (spec Step 4): FAIL, 0 of 6** - the same headline as
RESULTS10, with every cause different:

| expected edge | fitted line? |
|---|---|
| slab top rim | NO (normals: 0 circles; profile: refined rule saturates at the 3.05 table edge; ~9% of the rim lies outside the subject box) |
| slab bottom / underside rim | NO (no circles) |
| formwork ring | NO (sharp cells present at r 2.325-2.375, z 0.275, but 167 per bin < the 300 peak-bin acceptance) |
| core top inner rim | NO (the core cap is a separate component, outside the target) |
| core top outer rim | NO (not fitted at its expected r 0.95 / z 0.77; the profile cliff found, step 0.243 at r 0.676 / z 0.539, is the edge of the truncated core remnant inside the target, not the core top) |
| base ring top edge | NO (the base ring is below local z -0.43, outside the subject box) |

Per the spec this is a stop before cage work: the fit and rim gates are
**not reached** rather than failed, and no cage was built. The render check
is advisory and moot for the verdict; the fallback crop rendered at
iteration 6's exact cameras (`render_full2_original.png`,
`render_full2_original_zoom.png`, all crop components, the RESULTS10
render convention) reads unmistakably as the tower - circular slab with a
readable rim, concentric formwork rings on top, raised core, columns under
the slab - which matches the detector numbers: real structure, no fitted
lines under the unmodified acceptance rules.

**Verdict: FALLBACK.** The subprocess returns the cleaned raw segment,
`full2_tower_only.ply` (553,800 verts / 1,060,974 faces), with the failed
completeness scores in `full2_metadata.json`. Prop 6's verdict is
unchanged: it shipped from the smoke mesh.

## What voxel length does the tower actually need

The two TSDF runs bracket the resolution question and this run closes it:
at voxel 0.311 the target contains no edge structure at all (0 sharp
edges, 0.047 dome slope); at 0.0149 it contains 17,728 smoothed sharp
edges and a real 0.243 core cliff. Edge existence is satisfied at
0.0149, consistent with the ~0.05 target the fix aimed at; the runs do
not bracket the crossover more finely than "between 0.311 and 0.0149",
and nothing in this run's failures is cured by going finer - finer
voxels would sharpen the box clipping not at all and would likely part
more necks. **Voxel length is no longer the binding constraint.** What
binds now, in measured order:

1. The subject box is too tight for the subject it scopes to. It is
   derived from the inner half of the splat mass, then applied as a
   hard axis-aligned world box: 9% of the slab rim and the whole pit
   fall outside it. The named next iteration of the derivation is a
   margin (expand the box by a stated fraction of the subject extent,
   or derive it from a wider core fraction), re-measured the same way.
   It was not applied in this run: changing the rule mid-test would
   have muddied the three-way comparison this run exists to make.
2. Fine-voxel fusion fragments weakly observed junctions (the core
   neck), and the largest-component target rule then discards real
   parts of the object (45,733 verts of core cap). A production caller
   needs a target rule that keeps the object's components together, or
   a segmentation segment that already does.
3. The clustering acceptance thresholds (300 per peak bin, 800 support)
   are density-calibrated to the smoke mesh. At a 554k-vertex target
   the rim's sharp midpoints peak at 214 per bin. Whether the
   thresholds should scale with target size is a spec question this
   run poses with numbers; it does not answer it by loosening them
   mid-test.

## Files

Repo: branch `tsdf-voxel-scope` at a4ba6a1 (`tsdf_mesh.py`,
`tests/test_tsdf_mesh.py`, comment/doc updates in `orchestrator.py`,
`USAGE.md`, `SETUP.md`, `METADATA.md`).

On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/`):
`output-full/geometry/high_quality_mesh_scoped.ply` (raw fusion) and
`high_quality_mesh_scoped_clean.ply` (cleaned), `work-full/model/tsdf/
mesh_scoped.ply` + `mesh_scoped.ply.json` (stage output + record),
`logs/tsdf-scoped-leg-record.json`, `logs/tsdf-scoped.log`,
`code/run_tsdf_scoped.py`, `tsdf-voxel-scope/tsdf_mesh.py` (the branch
copy that ran), `prop-prototype/` (`full2_crop.py`, `full2_detect.py`,
`full2_diag.py`, `full2_tower_crop.ply`, `full2_tower_only.ply`,
`full2_profile.json`, `full2_detect.json`, logs).

On the Mac (`<LOCAL_FOLDER>/`): `full2_tower_crop.ply`,
`full2_tower_only.ply`, `full2_renders.py`, `full2_renders.log`, the two
renders.

In this folder: `RESULTS11.md` (this file), `full2_metadata.json`,
`full2_tower_only.ply`, `render_full2_original.png`,
`render_full2_original_zoom.png`.
