# splat2world: TSDF voxel-scope iteration 3 - voxel decoupled from the box margin, tower retest, residual diagnostic, base ring investigation (RESULTS13)

Date: 2026-12-01 (America/Denver). Iteration 3 on the RESULTS12 loose
ends: (A) the decoupling RESULTS12 named as its first lever - the
voxel now derives from the **unexpanded core extent** while fusion
keeps the expanded box (branch `tsdf-voxel-scope` at **2550f14**,
already landed and pushed before this retest; Mac suite **210 tests,
OK, 15 skipped**), (B) the scoped3 rebuild at the restored finer
voxel, (C) the tower retest under the RESULTS12 harness unchanged
(component-keeping target rule, density-scaled clustering
thresholds), (D) the residual diagnostic RESULTS12 posed, run across
all four full-run targets, and (E) the base ring investigation.
Headlines: coverage and resolution are no longer traded against each
other - the scoped3 mesh has the margined box of RESULTS12 at the
RESULTS11 voxel (**0.01495**, down from 0.0187), and its cleaned mesh
is **63% larger** (1,111,137 verts against 680,131). The retest fits
**2 of 6** expected edges (formwork ring and core top outer rim, up
from 1 of 6) and still **stops at the completeness gate, verdict
FALLBACK**. The residual diagnostic answers RESULTS12's open
question with a same-voxel replication: **residual does not scale
with voxel length on this data, and the 0.04 tolerance was left
unchanged**. The base ring investigation closes that question:
**the edge is absent from the splat itself as a sharp feature** -
it is not clipped, not lost in fusion, and not lost in cleanup.
No gate was loosened in this iteration, no cage was built.

---

## Fix A: voxel decoupling (repo, branch tsdf-voxel-scope, 2550f14)

**Design.** `subject_extent` now returns the core extent and the
expanded extent separately. The derived voxel is the **core
extent / 512**; the expanded box (core box plus the one-eighth
margin per side, unchanged from RESULTS12) still restricts which
depth samples fuse. The stage record names the source:
`voxel_extent_source: "subject_core_extent"`, alongside
`subject_core_extent` and `subject_expanded_extent`. Scene mode and
explicit voxel behaviour are unchanged.

**Effect on this scene, measured.** Same expanded box as RESULTS12
(world min [-4.721, -3.221, 0.458], max [4.846, 4.134, 5.663];
expanded extent 9.5672; margin 0.9567 per side), voxel
**0.0186859 -> 0.0149487** (core extent 7.6538 / 512), truncation
0.07474 -> 0.05979. Subject-masked share of pixels is essentially
unchanged (51.5% -> 51.7%: 158,601,860 of 306,773,568), so the
coverage the margin bought is kept in full.

**Tests.** `tests/test_tsdf_mesh.py` gains
`SubjectVoxelDecouplingTests`: the voxel is the core extent at
margin fractions 0, 1/8 and 1/4 alike, and
`voxel_extent_source` names the core extent for subject mode.
Mac full suite: **210 tests, OK (15 skipped)** (RESULTS12 baseline
208 / 14 skipped; the extra skip is the numpy-dependent decoupling
test on the Mac's broken numpy). Committed and pushed via the GUI
tmux route before this retest, remote-verified:
`2550f1466c559ee3ddddb918d5c04a85405f123a
refs/heads/tsdf-voxel-scope`. Main untouched. No code changed in
this iteration, so this branch has no new commit from RESULTS13.

## Fix B: the rebuild (the GPU workstation, tmux `tsdf-scoped3`, already landed)

Same driver shape as RESULTS11/12, stage script pointed at the
branch copy at 2550f14. First attempt failed before fusion (gsplat
JIT build: Ninja not on PATH in that shell); the rerun with the
fastergs environment on PATH and `CUDA_HOME` set completed.
Outputs uniquely named; the RESULTS11/12 meshes were not
overwritten.

| | RESULTS11 (scoped) | RESULTS12 (scoped2) | this run (scoped3) |
|---|---|---|---|
| subject box (world) | [-3.764, -2.265, 1.415] / [3.889, 3.177, 4.706] | [-4.721, -3.221, 0.458] / [4.846, 4.134, 5.663] | [-4.721, -3.221, 0.458] / [4.846, 4.134, 5.663] |
| extent used for voxel | 7.6538 (core, no margin) | 9.5672 (expanded) | **7.6538 (core, decoupled)** |
| voxel / truncation | 0.0149487 / 0.05979 | 0.0186859 / 0.07474 | 0.0149487 / 0.05979 |
| subject-masked pixels | 201,448,846 (65.7%) | 157,870,195 (51.5%) | 158,601,860 (51.7%) |
| fused verts / faces | 1,075,404 / 1,851,701 | 907,941 / 1,525,691 | **1,524,885 / 2,526,981** |
| cleaned verts / faces | 837,141 / 1,555,676 | 680,131 / 1,253,055 | **1,111,137 / 2,039,883** |
| components after cleanup | 2 | 2 | 2 (50,069 before, 50,067 small dropped) |
| stage wall time | 204.0 s | 226.4 s | 92.3 s fusion, 1.9 s cleanup |

Scoped3 is the first mesh to hold both ends of the RESULTS11/12
trade at once: the margined coverage of scoped2 at the finer voxel
of scoped. The cleaned mesh grows accordingly - more surface at
finer resolution inside the same box, not a bigger box.

## The retest (C): completeness 2 of 6, FALLBACK

Same crop cylinder, same local frame, both detectors, harness
exactly as RESULTS12 (fix C target rule, amendment D thresholds;
residual acceptance 0.04 unchanged - see the diagnostic below).
Crop 631,744 verts / 1,212,770 faces in 160 components; the
component-keeping rule keeps three: the largest (339,056), a
270,556-vert second mass, and a 19,729-vert slab/formwork fragment
- at the finer voxel the tower's geometry parts into two large
masses that the chaining rule (GAP 0.10) correctly keeps together.
Target **629,341 verts / 1,209,731 faces**, mean edge 0.0141.
Smoothed normals: 21,755 sharp edges >= 15 deg (1.222% of
1,779,620 interior edges). Amended thresholds at S = 21,755
(ratio 0.3697): peak **111**, support **296**, circle **222**
(old thresholds: 1 peak bin, 0 accepted clusters). Amended:
38 peak bins, 8 components, 5 support-accepted clusters,
5 circle candidates, **2 accepted circles**.

| expected edge | fitted line? |
|---|---|
| slab top rim | NO - no fitted line at (2.80, 0.134). The edge is in the mesh (5,120 support verts within 0.06, double RESULTS12) but its sharp midpoints form no accepted cluster at rim height; the sharp cells near r 2.8-3.1 sit at z 0.375-0.525 (formwork heights). Profile refined rule saturates at the 3.05 table edge again (z 0.589, the formwork band) - the same known mechanical failure as RESULTS10/11/12. |
| slab bottom / underside rim | NO - 4,777 support verts at (2.742, -0.021); no accepted cluster there. |
| formwork ring | **YES** - two accepted smoothed-normal circles in the formwork band: (2.4973, 0.2982, residual 0.0298) and (2.0602, 0.3281, residual 0.0384). The candidate closest to the expected ring, (2.3306, 0.3142), was fitted but residual-rejected at 0.0457, and the two outer-band candidates (2.6634, 0.4158, 0.0535) and (3.0729, 0.4032, 0.0402) were also rejected. First formwork fitted line on a margined full-run mesh. |
| core top inner rim | NO - 2,590 support verts at (0.497, 0.869); no fitted line there. No candidate cluster forms at r ~0.5 at any threshold bookkeeping. |
| core top outer rim | **YES** - profile: z_p99 cliff 0.824 -> 0.119 (step 0.705) at r 0.950. No accepted circle sits on the core top this run (RESULTS12's (0.865, 0.9217) circle does not recur), but the profile detector fits the rim cleanly, at the radius the smoke spec expects. |
| base ring top edge | NO - 0 support verts within 0.06 of (2.141, -0.346) in the target, the whole crop, the RAW scoped3 fusion and the cleaned mesh alike. See the investigation below: the edge is absent from the splat itself. |

Per the spec this is a stop before cage work: the fit and rim
gates are **not reached** rather than failed, and no cage was
built. The render check is advisory and moot; the fallback crop
rendered at iteration 6's exact cameras
(`render_full4_original.png`, `render_full4_original_zoom.png`)
reads as the tower with its core top and formwork present in
frame.

**Verdict: FALLBACK.** The subprocess returns the cleaned raw
segment, `full4_tower_only.ply` (629,341 verts / 1,209,731
faces), with the failed completeness scores in
`full4_metadata.json`. Prop 6's verdict is unchanged.

## Residual diagnostic (D): tolerance does NOT scale with voxel

RESULTS12 posed the question with numbers: the residual
acceptance (median <= 0.04) is smoke-calibrated, and TSDF edges
at voxel 0.015-0.019 carried 0.04-0.06 median residuals. This
run adds the decisive comparison RESULTS12 could not make: a
**second target at the same voxel as RESULTS11** (0.01495),
fused from a different (margined) box. Every fitted circle
candidate from every full-run target, at the amended clustering
thresholds:

| run | voxel | candidate (r, z) | residual median | at 0.04 |
|---|---|---|---|---|
| RESULTS11 retro (full2r) | 0.01495 | (3.0917, -0.0684) | 0.0247 | accept |
| RESULTS11 retro (full2r) | 0.01495 | (2.9557, -0.0293) | 0.0205 | accept |
| RESULTS11 retro (full2r) | 0.01495 | (1.8937, 0.4547) | 0.0368 | accept |
| RESULTS11 retro (full2r) | 0.01495 | (2.3795, 0.2756) | 0.0393 | accept |
| RESULTS11 retro (full2r) | 0.01495 | (3.002, 0.4127) | 0.0394 | accept |
| RESULTS11 retro (full2r) | 0.01495 | (0.7943, 0.8623) | 0.0404 | reject |
| RESULTS11 retro (full2r) | 0.01495 | (0.9385, 0.1492) | 0.0430 | reject |
| RESULTS12 (full3) | 0.01869 | (0.865, 0.9217) | 0.0379 | accept |
| RESULTS12 (full3) | 0.01869 | (2.251, 0.3175) | 0.0434 | reject |
| RESULTS12 (full3) | 0.01869 | (3.0636, 0.4039) | 0.0446 | reject |
| RESULTS12 (full3) | 0.01869 | (2.7017, 0.4377) | 0.0595 | reject |
| RESULTS13 (full4) | 0.01495 | (2.4973, 0.2982) | 0.0298 | accept |
| RESULTS13 (full4) | 0.01495 | (2.0602, 0.3281) | 0.0384 | accept |
| RESULTS13 (full4) | 0.01495 | (3.0729, 0.4032) | 0.0402 | reject |
| RESULTS13 (full4) | 0.01495 | (2.3306, 0.3142) | 0.0457 | reject |
| RESULTS13 (full4) | 0.01495 | (2.6634, 0.4158) | 0.0535 | reject |
| RESULTS10 (full) | 0.31146 | - (no candidates) | - | - |

(RESULTS10 produced no candidates at all; it contributes no
residual evidence either way.)

**Decision: NOT SUPPORTED. The tolerance stays at 0.04; no
amendment is recorded.** The reasoning is the same-voxel
replication. Candidate-median residuals by run: 0.0393 at voxel
0.01495 (RESULTS11), 0.0440 at 0.01869 (RESULTS12), 0.0402 at
0.01495 again (RESULTS13). The spread *within* one voxel size -
RESULTS13 alone spans 0.0298-0.0535 at 0.01495, and the two
0.01495 runs together span 0.0205-0.0535 - is larger than the
shift *between* voxel sizes. A linear voxel-scaled tolerance
(2.68 x voxel, i.e. 0.04 at 0.01495) would raise the RESULTS12
bar to 0.050 and accept candidates at residual/voxel 2.32 -
proportionally worse fits than several the finer mesh accepts -
while changing nothing at 0.01495, where 3 of this run's 5
candidates still fail. Which candidates fail is a property of
the individual edge (the formwork band's outer candidates are
the worst at every voxel), not of the voxel. The decoupling
already recovered the resolution the margin cost; the residual
failures that remain are not a voxel artefact and loosening the
tolerance for them would be fitting the gate to the noise.

## Base ring investigation (E): absent from the splat itself

The base ring top edge (local r 2.141, z -0.346) had 0 support
verts in every full-run target. Three stages could have lost
it; each was measured directly (`full4_diag.py`,
`full4_diag.json`):

| stage | support within 0.06 | support within 0.15 |
|---|---|---|
| splat means (3,254,775) | **18 means** (3 with opacity logit > 0) | 1,853 means (677 opaque) |
| RAW scoped3 fusion crop (766,677 verts) | **0** | 100 |
| cleaned scoped3 crop (631,744 verts) | **0** | 70 |
| full4 target (629,341 verts) | **0** | 70 |
| every prior full-run target (R10/R11/R12) | **0** | 0 / 38 / 39 |

The splat numbers are the verdict. At the ring's radius band
(r 2.0-2.3), the splat's 148,285 means concentrate at
z -0.1..+0.1 (117,007 means); the z histogram falls off a cliff
below that: 3,606 means at z -0.3..-0.2, **44 at z -0.4..-0.3**,
1 at z -0.5..-0.4. There is no population of Gaussians forming
a surface at the ring's height, at any opacity: within 0.06 of
the edge point there are 18 means in total, 3 of them opaque -
against the thousands of mesh verts the other five edges carry
at the same radius of support (2,590-5,120 in the full4
target). What the splat holds at low z is a smooth slope: its
5th-percentile z falls gradually with radius (-0.05 at
r 1.4-1.6 to -0.43 at r 3.2-3.4), and the fused meshes
reproduce exactly that slope (cleaned crop z_p05 -0.03 at
r 1.4-1.6 falling to -0.31 at r 3.2-3.4), with no step at the
ring radius in either.

**Conclusion: the base ring edge is absent from the splat
itself as a sharp feature.** It is not box clipping (the
margined box contains the ring's landmark circle at 100%,
RESULTS12), not fusion loss (the raw fusion has the same 0
support as the cleaned mesh), and not cleanup (cleanup only
thins 100 -> 70 verts within the wider 0.15 radius; the 0.06
count is 0 before and after). The smoke mesh has this edge
because the smoke capture's splat resolved the pit's low
structure; the full capture's splat does not - a capture /
training content gap in the pit, upstream of the entire mesh
stage. No mesh-stage or harness change can recover an edge
the splat does not contain; recovering it would need the
splat itself revisited (pit coverage in the capture or
training), which is outside this pipeline's scope.

## Five-way comparison

| measure | prop 6 (smoke) | RESULTS10 | RESULTS11 | RESULTS12 | RESULTS13 |
|---|---|---|---|---|---|
| voxel | n/a (GOF-era mesh) | 0.31146 | 0.0149487 | 0.0186859 | 0.0149487 |
| target verts | 3,516,258 | 638 | 553,800 | 375,174 | 629,341 |
| sharp edges >= 15 deg | 0.51% (~58,858) | 0 | 17,728 | 12,306 | 21,755 |
| circles fitted (accepted) | 13 | 0 | 0 (5 retro) | 1 (+1 profile rim) | 2 (+1 profile rim) |
| core cliff step | 0.678 | 0.047 | 0.243 (remnant) | 0.804 (core top) | 0.705 (core top) |
| completeness | PASS 6/6 | FAIL 0/6 | FAIL 0/6 | FAIL 1/6 | FAIL 2/6 |
| verdict | SHIP | FALLBACK | FALLBACK | FALLBACK | FALLBACK |

## What binds now, in measured order

1. **Detector concentration, not mesh content, for three of the
   four unfitted edges.** The slab top rim (5,120 support
   verts), slab underside (4,777) and core inner rim (2,590)
   are all present in the mesh at double RESULTS12's support,
   yet their sharp-edge midpoints never concentrate into an
   accepted cluster at the expected (r, z): the sharp cells
   pile up in the formwork band (z 0.30-0.53) at every radius.
   The smoothed-normal detector reads the formwork's texture
   as the scene's dominant edge signal and the rims' gentler
   breaks fall below the clustering floors even after
   amendment D's scaling. This is now the largest single
   blocker: 3 of the 4 remaining edges are detection failures
   on geometry that measurably exists.
2. **The base ring is closed: absent from the splat.** No
   further mesh-stage iteration can fit it. It stays an
   automatic completeness failure for this scene's full-run
   splat until the splat itself is revisited, so a 6-of-6 pass
   on this data is not reachable from the mesh side - the
   honest ceiling from here is 5 of 6, set by item 1.
3. **Formwork-band residuals remain the noisiest fits.** The
   accepted formwork circles sit at residuals 0.030-0.038
   while their band neighbours fail at 0.040-0.054 at the same
   voxel; the diagnostic (D) shows this is per-edge scatter,
   not a tolerance miscalibration, and the tolerance correctly
   stays at 0.04.

## Files

Repo: branch `tsdf-voxel-scope` at 2550f14 (`tsdf_mesh.py`,
`tests/test_tsdf_mesh.py`) - no new commit in this iteration.

On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/`):
`output-full/geometry/high_quality_mesh_scoped3.ply` (raw
fusion) and `high_quality_mesh_scoped3_clean.ply` (cleaned),
`work-full/model/tsdf/mesh_scoped3.ply` + record,
`logs/tsdf-scoped3-leg-record.json`, `logs/tsdf-scoped3.log`,
`logs/tsdf-scoped3-run2.log`, `prop-prototype/` (`full4_crop.py`,
`full4_detect.py`, `full4_diag.py`, `full4_tower_crop.ply`,
`full4_tower_only.ply`, `full4_profile.json`,
`full4_detect.json`, `full4_diag.json`,
`full4_metadata.json`, logs).

On the Mac (`<LOCAL_FOLDER>/`):
`full4_tower_crop.ply`, `full4_renders.py`,
`render_full4_original.png`,
`render_full4_original_zoom.png`.

In this folder: `RESULTS13.md` (this file),
`full4_metadata.json`, `full4_tower_only.ply`,
`full4_detect.json`, `full4_profile.json`, `full4_diag.json`,
`render_full4_original.png`,
`render_full4_original_zoom.png`, `scripts/full4_crop.py`,
`scripts/full4_detect.py`, `scripts/full4_diag.py`.
