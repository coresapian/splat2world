# TRELLIS.2 per-object completion: village run results

Step two of InstanceRecon (branch `instance-recon`), run 2026-12-01 on
ai-gpu (NVIDIA GeForce RTX 4060 Ti, 16 GB). Companion files:
`village-trellis2-completion.json` (the stage's own record) and
`village-trellis2-completion.log` (the batch run log).

## What ran

- Input: the step-one village decomposition (`output-full/segmentation`,
  153 views, 331 measured object meshes over 96 instances).
- Eligibility: largest measured part at or over 1,000 vertices, largest
  first. 46 instances eligible, 50 skipped (recorded per instance).
- Tier: 512 (the only tier expected to fit 16 GB; vendor states 24 GB
  necessary). Seed 0. Measured meshes were never modified; generated
  meshes went to `output-full/segmentation/completed/` with
  `_completed` in every name (45 files, 1.6 GB, 22,112,900 generated
  vertices in total).
- Result: **45 completed, 1 failed, 50 skipped.** Wall time about
  41 minutes for the batch (about 1 minute per object after a
  one-time pipeline load of about 90 seconds).

## The one failure

Instance 193 (`object_193_part4.ply`): `ValueError: zero-size array to
reduction operation minimum which has no identity`, raised inside the
vendor pipeline's `preprocess_image`. Diagnosed separately: the
instance's best-view projection is a thin strip at the top edge of
frame_000059.jpg (rows 0 to 95 at half scale), and the pipeline's
background-removal step found no foreground in the resulting crop, so
its bounding-box computation ran on an empty mask. The stage recorded
the failure per object and continued, as designed. A conditioning
fallback (next-best view when the vendor foreground mask is empty) is
the obvious follow-up; it was not added during this run.

## Agreement with the measured meshes (the honest headline)

Generated geometry is invented by the model as a whole; the record
verifies it against the step-one measured mesh by depth agreement from
every observed view (tolerance 0.426 scene units, twice the step-one
voxel length):

- 22 of 45 completed objects agree within tolerance (median absolute
  depth difference at or under 0.426); 23 of 45 are flagged
  `contradicts_measured`.
- Median depth difference across objects: minimum 0.054, median 0.442,
  maximum 1.195.
- Best case: instance 8 (1,770,197 generated vertices, median depth
  difference 0.054, does not contradict the measured mesh).
- Proof object: instance 27, the largest measured instance, generated
  748,086 vertices with median depth difference 1.009 and is flagged
  as contradicting the measured mesh.
- **0 of 45 generated meshes are watertight** (0 of 331 measured
  meshes' completions close either; the generated meshes are also not
  edge-manifold in the proof object). TRELLIS.2 completion at the 512
  tier on this aerial village scene produces complete-looking objects
  whose surfaces do not close and whose agreement with measurement is
  a coin flip. The mechanics, the 16 GB fit, and the per-object
  verification all work; the output quality on this scene is the
  negative result, recorded as such.

## Environment facts (what it actually took on ai-gpu)

The vendor `setup.sh` installs unpinned dependencies; three fixes were
needed beyond it, all inside the stage's own environment
(`trellis2-env`, Python 3.10, PyTorch 2.6.0+cu124):

- `transformers` must be 4.57.x (pinned 4.57.3). With transformers
  5.20.2 the vendor DINOv3 feature extractor fails
  (`'DINOv3ViTModel' object has no attribute 'layer'`).
- Sparse attention needs `SPARSE_ATTN_BACKEND=xformers` with
  `xformers==0.0.29.post3` installed. The vendor default is flash-attn
  (its build failed here), and the sparse config does not accept the
  sdpa backend that the dense attention uses (`ATTN_BACKEND=sdpa`).
- CuMesh was compiled against CUDA 12.8 CCCL headers overlaid on the
  local CUDA 12.1 toolkit; nvdiffrec needed the toolkit's stub
  `libcuda` on the library path. nvdiffrast, nvdiffrec_render,
  cumesh, o-voxel and flex_gemm all import and were exercised by the
  run.
- Graphics memory: the pipeline loads and unloads sub-models per
  stage; spot checks during sampling showed about 2.4 to 6.8 GB in
  use on the 16 GB card and no out-of-memory occurred in 46 objects
  at the 512 tier. A full-run peak figure was not captured.

## Stage fixes landed during this run (all on `instance-recon`)

- `cf1757f` Resolve views_seen indices: step one records view indices,
  not names (caught by the first one-object proof).
- `387c733` Build each raycasting scene once per mesh, not once per
  view (verification and view search rebuilt the hierarchy per view).
- `6dc6362` Score alignments against the generated sample, not the
  full mesh (the 24-rotation scoring rebuilt a nearest-neighbour tree
  over every generated vertex per rotation; the third object, with a
  1.77M-vertex generation, spent over ten minutes there. After the
  fix the same three objects took 3 minutes 33 seconds end to end in
  the diagnostic run, with identical depth-agreement numbers; the
  recorded alignment residuals are now sample-based, as the
  docstring states).
