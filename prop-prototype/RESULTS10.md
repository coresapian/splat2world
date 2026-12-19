# splat2world: FULL-run TSDF mesh stage + prop test on the full mesh (RESULTS10)

Date: 2026-11-30 (America/Denver). Ordered by the user: run the full run's TSDF mesh stage
from this chat (explicitly accepting that it duplicates the TSDF mesh gate chat's
assignment), then re-run the tower prop under the RESULTS6 spec with the new full-run
TSDF mesh as the source, and compare against prop 6.

Two halves: (1) the mesh stage, (2) the prop test. Headlines: the mesh stage now runs
and produced the pipeline's own full-run mesh in `output-full/geometry/`; the prop test
**stops at the spec's completeness gate, 0 of 6 expected edges fitted, verdict
FALLBACK**. The reason is measured and simple: at the voxel length the pipeline derives
for this scene, the tower is a 638-vertex smooth dome in the source mesh, and there is
no hard edge in it for either spec detector to fit. No gate was loosened, no cage was
built.

---

## Part 1: the TSDF mesh stage for the full run

**Wait first.** An InstanceRecon full run was using the GPU when this task started
(started 22:55, writing to `instance-recon/output-full/`). The mesh stage was queued in
tmux session `tsdf-full` on the GPU workstation behind a wait loop with visible markers and did not
start until that process exited (23:41, its own exit marker FULL5_EXIT_0). It was not
disturbed and nothing was written into its output folder.

**The command** (the repo orchestrator's own `build_tsdf_command`, driven through a
small driver, `splat2world-run/code/run_tsdf_full.py`, that calls the orchestrator's
stage functions exactly as `run_pipeline` does: stage, export copy, then
`clean_mesh_file` on the exported mesh):

```
<DATA_ROOT>/nvme1/splat2world-run/fastergs-env/bin/python
<DATA_ROOT>/nvme1/splat2world-run/instance-recon/repo/tsdf_mesh.py
  --splat <DATA_ROOT>/nvme1/splat2world-run/nerficg/output/FasterGS/fastergs_full_2026-11-30-16-37-04/final.ply
  --scene <DATA_ROOT>/nvme1/splat2world-run/work-full/scene-undistorted
  --output <DATA_ROOT>/nvme1/splat2world-run/work-full/model/tsdf/mesh.ply
  --image-scale-factor 0.5 --opacity-threshold 0.5 --voxel-length 0.0
```

(`tsdf_mesh.py` in that repo copy is byte-identical to repo main; image scale 0.5
matches the training config's IMAGE_SCALE_FACTOR.)

**Deviations, all recorded** (also in `logs/tsdf-full-leg-record.json` on the GPU workstation):

1. `--splat` and `--scene` path substitutions: the full run was launched directly in
   NeRFICG by the TSDF gate chat, not through the orchestrator, so the splat lives in
   the NeRFICG output folder (not `<work_dir>/model/final.ply`) and the undistorted
   scene is named `scene-undistorted` (hyphen), not the orchestrator's
   `scene_undistorted`. Arguments pointed at the real files; nothing copied or moved.
2. **`tsdf_mesh.py` had to be patched to run at all** (the GPU workstation copy only; original kept
   as `tsdf_mesh.py.bak-3x4-bug`). pycolmap's `cam_from_world().matrix()` returns a
   3x4 matrix; the script passed it straight to gsplat, whose rasterization asserts a
   4x4 view matrix (`AssertionError: torch.Size([1, 3, 4])`, first run). Fix, two
   hunks: `_cameras` pads the matrix into an identity 4x4 (the identical fix
   `instance_recon.py` already carries in the same repo), and the TSDF extrinsic
   assignment slices `[:3, :4]`. Same class of bug the InstanceRecon work fixed in its
   own file; this one was still live in `tsdf_mesh.py`. The fix belongs in the repo
   proper; it is currently only in the GPU workstation copy.
3. Launch environment: the tmux session is not a login shell, so the stage was
   launched with `fastergs-env/bin` on PATH (ninja), `XDG_CACHE_HOME` set to the
   run's cache, and `CUDA_HOME=/usr/local/cuda`. Without CUDA_HOME the gsplat JIT
   build fails (`cuda_runtime.h: No such file or directory` on the host-side files);
   with it, the extension built in 2m11s and the stage ran. Three failed attempts
   (view-matrix assert, ninja missing, CUDA headers missing) are all in
   `logs/tsdf-full.log` with their tracebacks; each was an environment or code defect,
   none was worked around by changing the stage's behaviour.

**Result** (stage wall time 12.3 s once running, cleanup 0.3 s):

| | vertices | faces |
|---|---|---|
| fused (`work-full/model/tsdf/mesh.ply`) | 144,571 | 187,899 |
| after Phase 7 cleanup (`output-full/geometry/high_quality_mesh.ply`) | 67,460 | 110,145 |

Fusion settings as recorded by the script's own JSON: 153 views, voxel length
**0.31146** (derived: scene extent 159.468 / 512), truncation 1.24585, opacity
threshold 0.5, masked pixels 1,885,115 of 306,773,568 (0.61%). Cleanup (orchestrator
`clean_mesh_file`, Config defaults: outlier sigma 5.0, min component 10 verts / 1%
fraction): outliers removed 26,748 verts; small components removed 50,363 verts;
components 9,310 → **14, not 1** (the 1% fraction floor keeps every component above
675 verts; the smoke cleanup reached 1 because its small components were all below
its 1% floor). The GLB conversion and collision stages were not run; this task was
the mesh stage plus cleanup.

---

## Part 2: the prop test on the full TSDF mesh (RESULTS6 spec)

**Localisation (spec Step 1), redone in the full frame.** Ground plane by RANSAC on
the work-full sparse points (66,125 of 106,056 inliers); tower centre from the camera
look-at intersection, median ray miss **0.357** (smoke frame: 0.358, a good
cross-check that both reconstructions centre on the same object). Frame saved as
`full_local_frame.json` on the GPU workstation. The two frames are close in scale: slab top height
measures 0.128 in both, core top landmarks agree within ~0.05.

**Crop and target (spec Step 2).** Same cylinder as the smoke crop (local r ≤ 3.4,
z in [-1.7, 1.35]) from the cleaned exported mesh. The crop is a single connected
component, so the target (largest component) is the whole crop:

| | smoke mesh (prop 6) | full TSDF mesh (this test) |
|---|---|---|
| scene mesh verts | 19,301,077 | 67,460 |
| tower crop verts / faces | 3,804,371 / 7,638,004 | 638 / 1,181 |
| tower-only target verts | 3,516,258 | 638 |
| target mean edge length | ~0.02 (scan triangles) | 0.2946 (≈ the TSDF voxel) |
| target z range | full tower + pit | [-0.459, +1.072] (no pit, no columns, no base ring) |

The raw fused mesh's crop is the same (641 verts): the sparseness is in the fusion,
not the cleanup. At voxel 0.311 the slab (diameter ~5.6 units) is ~18 voxels across.

**Detector (i), smoothed normals** (prototype machinery unmodified; smoothing
iterations k = 4 per the prototype's own rule at this mean edge length):

| | smoke target | full target |
|---|---|---|
| interior edges | ~11.45M | 1,725 |
| raw angles ≥ 35° | 29% of edges (≥35°, iter1) | 4.46% |
| smoothed angles ≥ 15° | 0.51% | **0.0%** (0 edges; 27 edges ≥ 10°) |
| circles fitted (acceptance: ≥600 pts, residual ≤ 0.04) | 11 (+2 profile = 13) | **0** |

**Detector (ii), radial height profile** (0.025 bins, iter3 rules unmodified):
slab top plateau z-mode 0.150 on a peak bin of 34 verts (smoke: thousands per bin);
median z_p99 over the slab radii is 0.128, the same top height as the smoke mesh.
But the refined rim rule **saturates**: bin counts at slab radii have an interior
median of 6 verts per bin (smoke: ~30,000) and never collapse outward, so the
"last full-density bin" is the edge of the scanned table (r 3.05), which is the
table boundary, not a rim. Core: z-mode 0.87 on 9 verts; the refined cliff rule's
mechanical output is r 1.026, but the z_p99 step across it is **0.507 → 0.460
(0.047)**, a dome slope crossing the 0.5 level, against the smoke core's real cliff
of **0.773 → 0.095 (0.678)**. There is no cliff.

**Completeness gate (spec Step 4): FAIL, 0 of 6.**

| expected edge | fitted line? |
|---|---|
| slab top rim | NO (normals: none; profile: density never collapses, rule saturates at table edge) |
| slab bottom / underside rim | NO (no circles; underside structure absent) |
| formwork ring | NO |
| core top inner rim | NO |
| core top outer rim | NO (profile crossing is a 0.047 dome slope, not a cliff; normals: none) |
| base ring top edge | NO (base ring absent from the mesh; target z ≥ -0.459) |

Per the spec this is a stop before any cage work: no cage, no snap/crease, no trim,
no subdivision, and the fit/rim gates are **not reached** rather than failed. The
render check is advisory and moot (no fitted prop); the fallback source rendered at
iteration 6's exact cameras (`render_full_original.png`, `render_full_original_zoom.png`)
reads as a smooth low dome with a raised lump for the core, individual triangles
~0.3 units wide, which is the same fact as the detector numbers.

**Verdict: FALLBACK.** The subprocess returns the cleaned raw segment,
`full_tower_only.ply` (638 verts / 1,181 faces), with the failed completeness scores
in `full_metadata.json`. Prop 6's verdict does not carry over and is not changed:
prop 6 shipped from the smoke mesh under the user's measured-gates ruling; this test
shows the same spec, fed the full run's TSDF mesh, refuses the same object because
the source does not contain its edges.

## What this means, plainly

The mesh route changed the resolution, and the resolution is the whole story. The
pipeline derives its TSDF voxel from the whole scene extent (159 units, terrain
included), landing at 0.311; the tower is 3.5% of that extent. The GOF-era smoke
mesh resolved the tower with 3.8 million crop vertices; the full TSDF mesh resolves
it with 638. Every downstream number follows from that ratio. If the prop subprocess
is ever run against TSDF meshes in production, the open question this test leaves
is the mesh stage's voxel derivation (extent from the whole splat, outliers and
terrain included), not the prop spec: the spec's gate correctly identified a
source with no edges to fit.

## Files

On the GPU workstation (`<DATA_ROOT>/nvme1/splat2world-run/`): `output-full/geometry/high_quality_mesh.ply`
(the stage output), `work-full/model/tsdf/mesh.ply` + `mesh.ply.json` (raw fusion),
`logs/tsdf-full-leg-record.json` (command, deviations, counts, durations),
`logs/tsdf-full.log` (full log incl. the three failed attempts), `code/run_tsdf_full.py`
(driver), `prop-prototype/` (`full_local_frame.json`, `full_localise.py`,
`full_tower_crop.ply`, `full_tower_only.ply`, `full_crop.py`, `full_detect.py`,
`full_profile.json`, `full_detect.json`).

On the Mac (`<LOCAL_FOLDER>/`): `full_tower_crop.ply`,
`full_tower_only.ply`, `full_renders.py`, `full_renders.log`, the two renders.

In this folder: `RESULTS10.md` (this file), `full_metadata.json`,
`render_full_original.png`, `render_full_original_zoom.png`.
