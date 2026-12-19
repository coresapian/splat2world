# splat2world: TSDF voxel-scope iteration 2 - box margin, component-keeping target rule, density-scaled thresholds, tower retest (RESULTS12)

Date: 2026-12-01 (America/Denver). Iteration 2 on the RESULTS11 loose
ends, applying the three fixes RESULTS11 named, each measured before
and after: (A) a subject-box margin in `tsdf_mesh.py`, (B) the rebuild
with it, (C) a component-keeping target rule in the prop harness,
(D) density-scaled clustering thresholds as a recorded spec amendment,
(E) the tower retest. Headlines: the margin is landed and pushed
(branch `tsdf-voxel-scope` at **96f049e**, suite 208 on the Mac); the
rebuilt mesh covers the whole subject (slab rim circle 91.0% -> 100%
inside the fusion box); the amended harness fits its **first circles on
a full-run mesh** (5 accepted on the RESULTS11 mesh retroactively, 1 on
the new mesh) and the profile finds the core top outer rim in both;
the retest still **stops at the completeness gate, now 1 of 6, verdict
FALLBACK** - and the measured reason moved again: the margin as landed
derives the voxel from the expanded extent, so it bought coverage with
resolution (0.0149 -> 0.0187), and the coarser mesh's circle candidates
fail the residual acceptance the finer mesh's pass. No gate beyond the
recorded amendment was loosened, no cage was built.

---

## Fix A: subject-box margin (repo, branch tsdf-voxel-scope)

**Design.** `subject_extent` now expands the core percentile box on
every side by a uniform margin of **one eighth of the core extent**
(`SUBJECT_BOX_MARGIN_FRACTION = 0.125`, `subject_margin`,
`expand_box`), and returns the EXPANDED box and the expanded box's
largest side as the extent - so **the derived voxel is computed from
the expanded box** (stated design choice; the alternative, voxel from
the unexpanded core extent, is the decoupling named as the next lever
below). Scene mode and explicit voxel behaviour are unchanged. The
stage record gains `subject_box_margin_fraction` and
`subject_box_margin` (the latter recovered exactly via
`margin_from_expanded_extent`: the largest side grows by exactly two
margins).

**Why one eighth, measured.** Before choosing, the RESULTS11 landmark
circles were re-measured against candidate margins
(`margin_diag.py`, box+truncation membership, 8,000 samples per
circle):

| margin fraction | margin (units) | slab rim | formwork | base ring r2.97 | pit wall r3.20 | voxel |
|---|---|---|---|---|---|---|
| 0 (RESULTS11) | 0 | 91.2% | 80.2% | 96.7% | 78.2% | 0.01495 |
| 1/16 | 0.478 | 100% | 100% | 100% | 100% | 0.01682 |
| **1/8 (landed)** | **0.957** | **100%** | **100%** | **100%** | **100%** | **0.01869** |

One sixteenth is the smallest fraction that recovers every landmark;
one eighth doubles that headroom for subjects whose landmarks are not
pre-measured, and keeps the derived voxel at 0.0187, under the 0.05
ceiling the derivation targets.

**Tests.** `tests/test_tsdf_mesh.py` gains `SubjectMarginTests` (4):
the fraction constant and margin arithmetic, box expansion on every
side, the margin round-trip through the expanded extent, and
`subject_extent` returning the expanded box with the subject-mode
voxel deriving from it. Mac full suite: **208 tests, OK (14 skipped)**
(baseline 204 / 12 skipped; the +2 skips are the numpy-dependent new
tests on the Mac's broken numpy). On the GPU workstation the file runs **14/14 OK,
none skipped**. Committed and pushed via the GUI tmux route,
remote-verified: `96f049e17526966c32397fac0af5799f069f6f9c
refs/heads/tsdf-voxel-scope`. Main untouched.

## Fix B: the rebuild (the GPU workstation, tmux `tsdf-scoped2`)

Same driver shape as RESULTS11 (`code/run_tsdf_scoped2.py`, the
orchestrator's own `build_tsdf_command` -> stage -> export ->
`clean_mesh_file`), stage script pointed at the branch copy at
96f049e, same two recorded path substitutions. Outputs uniquely named;
the RESULTS11 meshes were not overwritten (timestamps verified).

| | RESULTS11 (scoped) | this run (scoped2) |
|---|---|---|
| subject box (world) | [-3.764, -2.265, 1.415] / [3.889, 3.177, 4.706] | [-4.721, -3.221, 0.458] / [4.846, 4.134, 5.663] |
| extent used | 7.6538 | 9.5672 (expanded) |
| voxel / truncation | 0.0149487 / 0.05979 | 0.0186859 / 0.07474 |
| subject-masked pixels | 201,448,846 (65.7%) | 157,870,195 (51.5%) |
| fused verts / faces | 1,075,404 / 1,851,701 | 907,941 / 1,525,691 |
| cleaned verts / faces | 837,141 / 1,555,676 | 680,131 / 1,253,055 |
| components after cleanup | 2 | 2 |
| stage wall time | 204.0 s | 226.4 s (incl. a fresh-cache gsplat JIT build), cleanup 1.4 s |

The cleaned mesh is smaller despite the bigger box: the voxel grew
25% with the expanded extent, and surface density falls with voxel
area. That trade is the run's central measurement, not an accident:
it is priced into the retest below.

## Fix C: component-keeping target rule (prop harness only)

**Rule** (`full3_detect.py`; harness stand-in, NOT a spec change):
process the crop's components in size order; keep the largest; keep
any further component with **>= 500 verts** whose local-frame bounding
box intersects the kept set's bounding box expanded by **GAP = 0.10
units** on every side, chaining (the kept box grows as components are
admitted). 0.10 units is ~5 voxels at 0.0187 and ~7x the target mean
edge: a bridge across a parted neck, far below any feature size.

**What it selects on the RESULTS11 crop (retroactive check, prefix
full2r):** largest 553,800 + **the 45,733-vert core cap** (label 2,
bbox r <= 0.99, z 0.27-1.19 - exactly the component RESULTS11's
largest-only rule discarded) + a 4,291-vert pit-edge strip (label 19,
z -0.15 to 0.04). Target 603,824 verts. With the cap in the target,
the profile's core rim appears there too (see Fix D retro).

**On the scoped2 crop:** 141 components; kept = largest 367,109 +
an 8,065-vert off-axis slab/formwork fragment (label 27). The core
cap is not separate at voxel 0.0187: the target contains the core top
directly (1,337 points above z 0.95, core z-mode 0.81, peak 2,130).
Target 375,174 verts / 723,316 faces, mean edge 0.0177.

## Fix D: clustering threshold scaling (recorded spec amendment)

**Amendment.** The acceptance counts (300 per peak (z, r) bin, 800
cluster support, 600 circle points) were calibrated on the smoke
target. They now scale with the target's own selected-threshold
smoothed sharp-edge count S against the smoke baseline
S_smoke = 58,858 (iter2_feature_stats.json, thr 15 deg by the
<= 400k rule):

```
threshold = max(floor, round(base * S_target / S_smoke))
floors: peak bin 20, cluster support 50, circle points 50
```

The residual acceptance (median <= 0.04) is a geometric tolerance and
does not scale. The completeness gate's structure (expected groups,
fitted-or-not per group) is unchanged. Bookkeeping is recorded under
both the old and the amended thresholds in every run.

**On the scoped2 target:** S = 12,306, ratio 0.2091 -> peak 300 ->
**63**, support 800 -> **167**, circle 600 -> **125**. Old thresholds:
0 peak bins, 0 clusters (largest bin 235). Amended: 42 peak bins, 11
components, 4 support-accepted clusters, 4 circle candidates, **1
accepted circle** (below).

**Retroactively on the RESULTS11 target (full2r):** S = 20,295, ratio
0.3448 -> peak **103**, support **276**, circle **207**. Old: 0
accepted. Amended: 39 peak bins, 7 accepted clusters, 7 candidates,
**5 accepted circles** - (3.0917, -0.0684, residual 0.0247),
(2.9557, -0.0293, 0.0205), **(2.3795, 0.2756, 0.0393) the formwork
ring**, (3.002, 0.4127, 0.0394), (1.8937, 0.4547, 0.0368) - plus the
profile core rim at (1.000, 0.918) once Fix C puts the cap in the
target. Two candidates rejected on residual: (0.9385, 0.1492, 0.0430)
and (0.7943, 0.8623, 0.0404), the latter the core top inner region.
Retro completeness would have been **3 of 6** (formwork ring, slab
underside, core top outer) against the 0 of 6 RESULTS11 recorded.

## The retest (E): completeness 1 of 6, FALLBACK

Same crop cylinder, same local frame, both detectors, spec as amended
by D, target by C. Crop 376,820 verts / 725,293 faces; target 375,174
verts (above). Smoothed normals: 12,306 sharp edges >= 15 deg
(1.155% of 1,065,798 interior edges).

| expected edge | fitted line? |
|---|---|
| slab top rim | NO - no fitted line at (2.80, 0.134). The edge is in the mesh (2,397 support verts within 0.06) but its sharp midpoints form no accepted cluster at rim height; the sharp cells near r 2.8 sit at z 0.375-0.525 (formwork heights). Profile refined rule saturates at the 3.05 table edge again (z 0.608, the formwork band) - the same known mechanical failure as RESULTS10/11. |
| slab bottom / underside rim | NO - 2,835 support verts at (2.742, -0.021); no accepted cluster there. |
| formwork ring | NO as a fitted line - two candidates fitted in the formwork bands, (2.251, 0.3175) and (2.7017, 0.4377), both rejected on residual_median 0.0434 / 0.0595 vs the 0.04 acceptance. Present, clustered, fitted, residual-rejected. |
| core top inner rim | NO - 2,008 support verts at (0.497, 0.869); no fitted line there. |
| core top outer rim | **YES** - profile: z_p99 cliff 0.926 -> 0.122 (step 0.804) at r 0.976; plus the run's one accepted smoothed-normal circle (0.865, 0.9217, residual 0.0379) sits on the core top. First expected edge fitted on a full-run mesh. |
| base ring top edge | NO - 0 support verts within 0.06 of (2.141, -0.346) in every full-run target (RESULTS10, 11, 12 alike). The low structure in the target is a smooth slope (z_min -0.11 at r 1.6 falling to -0.39 at r 3.0): the ring edge is not in the TSDF geometry. The margined box contains its landmark circle at 100%, so this is a fusion-content absence, not clipping. |

Per the spec this is a stop before cage work: the fit and rim gates
are **not reached** rather than failed, and no cage was built. The
render check is advisory and moot; the fallback crop rendered at
iteration 6's exact cameras (`render_full3_original.png`,
`render_full3_original_zoom.png`) reads as the tower with its core
top present in frame.

**Verdict: FALLBACK.** The subprocess returns the cleaned raw
segment, `full3_tower_only.ply` (375,174 verts / 723,316 faces), with
the failed completeness scores in `full3_metadata.json`. Prop 6's
verdict is unchanged.

## Four-way comparison

| measure | prop 6 (smoke) | RESULTS10 | RESULTS11 | RESULTS12 |
|---|---|---|---|---|
| voxel | n/a (GOF-era mesh) | 0.31146 | 0.0149487 | 0.0186859 |
| target verts | 3,516,258 | 638 | 553,800 | 375,174 |
| sharp edges >= 15 deg | 0.51% (~58,858) | 0 | 17,728 | 12,306 |
| circles fitted (accepted) | 13 | 0 | 0 | 1 (+1 profile rim) |
| core cliff step | 0.678 | 0.047 | 0.243 (remnant) | 0.804 (core top) |
| completeness | PASS 6/6 | FAIL 0/6 | FAIL 0/6 | FAIL 1/6 |
| verdict | SHIP | FALLBACK | FALLBACK | FALLBACK |

## What binds now, in measured order

1. **Margin and resolution are coupled in the landed design.** The
   voxel derives from the expanded extent, so the margin raised the
   voxel 0.0149 -> 0.0187. The retro run isolates the cost: on the
   finer RESULTS11 mesh the amended harness accepts 5 circles at
   residuals 0.020-0.039, while the coarser scoped2 mesh's formwork
   candidates fail at 0.043-0.060. **Next lever: derive the voxel
   from the UNEXPANDED core extent while fusing the expanded box** -
   coverage of the margined box at the finer voxel. It is a one-line
   design change in the same function, and this run's numbers predict
   its effect directly.
2. **The residual acceptance (0.04) is smoke-calibrated.** TSDF edges
   at voxel 0.015-0.019 carry 0.04-0.06 median residuals. Whether the
   tolerance should scale with voxel length is a spec question this
   run poses with numbers (accepted at 0.020-0.039 on the finer mesh,
   rejected at 0.043-0.060 on the coarser); it was not loosened here.
3. **Mesh content, not process:** the base ring edge exists in the
   smoke mesh and in none of the three TSDF fusions (0 support verts
   in all three targets), and the slab rim produces no concentrated
   sharp cluster in any TSDF target despite thousands of support
   verts. Both point at the fusion's behaviour in the pit and at the
   rim, upstream of every harness rule.

## Files

Repo: branch `tsdf-voxel-scope` at 96f049e (`tsdf_mesh.py`,
`tests/test_tsdf_mesh.py`).

On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/`):
`output-full/geometry/high_quality_mesh_scoped2.ply` (raw fusion) and
`high_quality_mesh_scoped2_clean.ply` (cleaned),
`work-full/model/tsdf/mesh_scoped2.ply` + record,
`logs/tsdf-scoped2-leg-record.json`, `logs/tsdf-scoped2.log`,
`code/run_tsdf_scoped2.py`, `prop-prototype/` (`margin_diag.py`,
`full3_crop.py`, `full3_detect.py`, `full3_tower_crop.ply`,
`full3_tower_only.ply`, `full3_profile.json`, `full3_detect.json`,
`full2r_detect.json`, `full2r_tower_only.ply`, logs).

On the Mac (`<LOCAL_FOLDER>/`): `full3_tower_crop.ply`,
`full3_tower_only.ply`, `full3_renders.py`, the two renders.

In this folder: `RESULTS12.md` (this file), `full3_metadata.json`,
`full3_tower_only.ply`, `full3_detect.json`, `full3_profile.json`,
`full2r_detect.json`, `render_full3_original.png`,
`render_full3_original_zoom.png`, `scripts/full3_crop.py`,
`scripts/full3_detect.py`, `fixA_iter2.diff`.
