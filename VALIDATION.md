# splat2world Phase 5: Validation and Acceptance Criteria

This document is the acceptance definition for one splat2world pipeline
run. It says, in plain English and with numbers, what is measured, and
what counts as pass, warn, and fail for each measurement.

The companion script `validate.py` applies this document automatically.
It reads a finished run's output folder (and, when available, its work
folder), prints a one page verdict, and exits with a non-zero code on a
fail. A human still does the visual checks listed at the end. No script
can judge whether a mesh looks like the real place.

Phase 5 in the engineering plan says: validate on real captures and
tune parameters for the RTX 4060 Ti 16 GB. This document and script are
the harness for that work. They are not the validation result itself.
The real end to end validation is still pending a set up 4060 Ti
machine. See "Status" at the end.

## Standing rule on test data

Acceptance evidence must come from a real capture or a known published
dataset. Self generated test images and self generated test scenes do
not count as validation evidence, ever.

The first real capture for this harness is the published SplatScene
sample training footage. It is not in this repository (`captures/`
is git-ignored, and no copy is in the clone); it lives on the
machine that runs the validation:

```
captures/dji-mini4pro-video.mp4
885,958,944 bytes
SHA-256 bd143078d08f59baf45a3ce898e6e6dcdc51bfb3afab8c2c7b0e49a8276851c2
Source: SplatScene published sample, DJI Mini 4 Pro flight footage
```

The unit tests for `validate.py` use small structural fixture folders
(headers and metadata only, no scene imagery). Those fixtures prove the
checker works. They are not validation evidence for the pipeline.

## What a run produces (Phase 1 layout, verified in orchestrator.py)

```
output/
  geometry/
    high_quality_mesh.ply    faithful mesh from TSDF depth fusion
    collision_mesh.glb       collision mesh from splat-transform
    scene.voxel.json         voxel grid the collision mesh was built from
    scene.voxel.bin          companion voxel data, when written
  visuals/
    scene.ply                trained Gaussian splat
  segmentation/              reserved in Phase 1, per object files in Phase 3
  metadata.json

work folder (beside the output folder, named <output>-work by default):
  scene/images/              frames extracted from the video
  scene/sparse/0/            COLMAP sparse model (cameras, images, points)
  model/                     FasterGS model (NeRFICG output)
```

Phase 1 `metadata.json` fields, verified in the code: `input`,
`dry_run`, `iterations`, `image_scale_factor`, `seed_pos`, `voxel_size`,
`collision_mesh`, `matcher`, `stage_durations_seconds`, `outputs`,
`output_dir`.

Note two gaps between the plan and Phase 1 as built. The plan's output
spec names `high_quality_mesh.glb`; Phase 1 delivers
`high_quality_mesh.ply`, exactly as the TSDF stage fuses
it. This harness accepts the Phase 1 layout as built. (Phase 6 later
closed the first gap: its `mesh_to_glb` stage makes the GLB the
primary mesh and retains the PLY beside it. See check 12.) The plan's
metadata list names Gaussian count, mesh triangle count, and video
memory peaks; Phase 1 metadata does not contain any of those three.
This harness derives Gaussian count and triangle count from the PLY
file headers instead, and treats video memory as a warn when absent.

## Dependency on Phase 4 (settled 2026-11-29)

Phase 4 adds quality checks and richer metadata on its own branch
(`phase4-quality`, chat bdc59f7d-3a85-4c31-992b-4018cf162c8d). At the
time this harness was first written, that branch had not diverged
from Phase 1 (both at d76f5ed), so the exact new field names were
not settled. They are now: Phase 4 shipped at commit 30a6ad2, and
the layout below was verified both from the Phase 4 chat's direct
report and by reading its `orchestrator.py` in its worktree.

Phase 4 adds exactly ONE top level metadata key, `quality_checks`,
with subkeys `passed` (true, false, or null when skipped),
`skipped`, `reason`, `thresholds`, `checks`, and `summary`. The
`checks` entries were originally named `colmap_registered_fraction`,
`high_quality_mesh_ply`, `splat_gaussian_count`, and
`collision_mesh_glb`, each with `name`, `passed`, `measured`,
`thresholds`, and `detail`; commit 8d568a1 added a fifth,
`segmentation_outputs`, and a per check `skipped` field (see check
11's follow on note). The `summary` keys are
`colmap_extracted_images`, `colmap_registered_images`,
`colmap_registered_fraction` (a fraction between 0 and 1, not a
percent), `mesh_vertex_count`, `mesh_face_count`, `mesh_size_bytes`,
`gaussian_count`, `splat_size_bytes`, and
`collision_mesh_size_bytes`, plus (8d568a1)
`segmentation_enabled`, `segmentation_expected_objects`, and
`segmentation_present_objects`. Metadata is written before a failed
check raises, so a failed run still carries the full record. A dry
run records `skipped` true and `passed` null.

Conflicts with this harness's first guesses, surfaced and fixed, not
picked silently: the first version looked for `frames_extracted`,
`registered_images`, `registration_rate`, and
`mesh_triangle_count`. The real names are `colmap_extracted_images`,
`colmap_registered_images`, `colmap_registered_fraction`, and
`mesh_face_count`. The harness now reads the real names (check 11,
and the summary as a source for checks 2 and 3).

To stay safe, `validate.py` does not require any Phase 4 field. It:

1. Reads every value it needs from files that already exist in
   Phase 1 (PLY headers, the GLB header, the voxel JSON, the COLMAP
   text model, and the Phase 1 metadata fields above).
2. If richer fields ARE present, uses them. Recognised names, searched
   at the top level of `metadata.json` and inside any nested object:
   `frames_extracted`, `registered_images`, `registration_rate`,
   `gaussian_count`, `mesh_triangle_count`, `mesh_face_count`.
3. Warns, never fails, when an optional richer field is absent.

Update, 2026-11-29: the Phase 2 half of this dependency IS settled.
Phase 2 confirmed its exact shape directly (see check 10): one top
level `vram` object with `peak_mib` and `available`. The harness was
updated to read that exact shape as its primary VRAM source, because
its first spelling list (`vram_peak_mb` and friends) would not have
matched `vram.peak_mib`. That conflict was surfaced to the Phase 2
chat, not picked silently. The Phase 4 half remains open above.

That re-check is done (see above). `quality_checks` itself is still
not required for a verdict on a pre Phase 4 run: absent warns in
check 11, it does not fail. On a run that carries it, its `passed`
value is binding: see check 11.

## Out of scope: the Hierarchical 3D Gaussians path (Phase 2b)

Added 2026-11-29 from the Phase 2b design chat (branch
`phase2b-design`, commit 7f4bd24, design only, no pipeline code).

Every criterion in this document applies to the Phase 1 path only:
COLMAP, then FasterGS training and TSDF depth fusion,
then splat-transform. Hierarchical 3D Gaussians (H3DGS) is a different
trainer, not a stage inside that path. Per the Phase 2b design, it
consumes per camera image folders, a hierarchical mapper COLMAP
model, and per image depth maps, and it produces per chunk splats
plus a consolidated `merged.hier` file, and NO mesh.

Two claims are therefore untested, and this harness does not assume
either of them:

1. That TSDF depth fusion works on H3DGS
   Gaussians.
2. That splat-transform works on an H3DGS chunk splat.

The Phase 2b recommended option includes a standalone pass or fail
experiment for exactly those two claims, with output files kept as
evidence, before any H3DGS mode is built. Until that experiment
passes and David rules on the open Phase 2b decisions (which option,
whether a viewing only large scene output is acceptable or the
hybrid mesh is non-negotiable at every scale, coarsest acceptable
resolution, largest intended scene, and the VRAM warn and stop
thresholds), there are no H3DGS acceptance criteria, `merged.hier`
and chunk splats are not graded by `validate.py`, and a run produced
by an H3DGS mode must not be reported as passing or failing this
document. It needs its own acceptance section, written from the
experiment evidence.

Planned shape of that future section, recorded 2026-11-29 from the
Phase 2b reply, so the work is planned without changing the harness
now (Phase 2b explicitly said: do not change the harness until David
rules):

1. A chunked run cannot pass the Phase 1 profile by construction,
   and the Phase 1 profile must not be loosened to fit it. The
   proposed chunked stage names, from the H3DGS authors' own
   scripts, are: `h3dgs_generate_colmap` (hierarchical mapper,
   replaces `colmap_mapper`), `h3dgs_generate_chunks`,
   `h3dgs_generate_depth`, `h3dgs_scaffold_train`,
   `h3dgs_chunk_train` (per chunk), `h3dgs_hierarchy_build` (per
   chunk), `h3dgs_hierarchy_optimize` (per chunk, their train_post
   at 15,000 iterations), and `h3dgs_consolidate`. There is no
   `fastergs_train` and no `tsdf_mesh` in that mode, and collision
   is at best per chunk, not the single Phase 1 `collision` stage.
2. The future profile is keyed off the mode recorded in metadata:
   a run declares its mode, and the grader applies the profile for
   that mode. No mode field exists in Phase 1 metadata yet; adding
   one is part of building the chunked mode, not of this harness.
3. The future profile needs its own runtime expectation, set from a
   real measured chunked run on the 4060 Ti, not extrapolated. The
   Phase 1 bands (pass 4 hours or less, fail over 8 hours) would
   reject a working chunked run: the H3DGS authors' own toy example
   (1,500 images, 2 chunks) took about 313 minutes in total (47
   calibration, 95 chunk generation, 171 optimization) on an RTX
   A6000 with 48 GB, and a 16 GB 4060 Ti running chunks serially is
   expected to exceed 8 hours on a real scene.
4. Segmentation is out of scope for the chunked profile entirely
   (Phase 3 follow up, 2026-11-29). Check 9 grades only the flat
   Phase 1 pipeline shape. Phase 3's stage consumes a VCAR data root
   model directory per scene (`cfg_args`,
   `point_cloud/iteration_30000/point_cloud.ply`, `images/`,
   `sparse/0`, masks) plus a prompt CSV; it does not read
   `visuals/scene.ply`. A chunked run produces no single VCAR ready
   model (N chunk splats, no mesh, and `merged.hier` feeds nothing
   downstream), so per chunk VCAR would be a separate variant that
   nobody has designed. The chunked profile must not carry a
   segmentation criterion until that variant is designed and built.

## Phase 8 metadata schema (settled 2026-11-29)

Phase 8 (branch `phase8-metadata`, commits f9583d8, b688065, and
4fbfe67) published METADATA.md as the authoritative metadata
schema and fixed the Phase 1 base gaps. Verified against its code:
top level `gaussian_count`, `mesh_vertex_count`, `mesh_face_count`,
and `mesh_triangle_count` are integers on real runs and null on dry
runs, all read from the same exported PLY headers this harness
reads, so they match the file checks by construction.
`mesh_triangle_count` is an alias of the same value as
`mesh_face_count` (one variable, two names, recorded in their code
because the plan and Phase 4 use different names); this harness
reads `mesh_face_count` and never searches for the triangle name.
On a merged run with Phase 7 cleanup, the top level mesh counts are
post cleanup values. Because this harness's numeric search checks a
dictionary's own keys before nested ones, these top level counts
are read before Phase 4's summary counts once Phase 8 is merged;
that is safe only because the values and definitions are identical,
which is now part of the recorded contract. Also new and always
present on their branch: `fps` and `total_duration_seconds`
(neither is graded here; the runtime check still sums the per stage
durations). Absence rules that matter to this harness, all already
its behaviour: `vram`, `segmentation`, `quality_checks`, and
`mesh_cleanup` are branch keys, absent until merged, and absence
warns or falls back, never silently passes. A stage failure on any
branch writes no metadata.json at all (the one exception is a Phase
4 quality failure, which writes metadata before raising), so a
failed run presents to check 1 as a missing metadata file and
fails, which is the correct grade.

## Acceptance table

Overall verdict: FAIL if any single check fails, WARN if no check
fails but at least one warns, PASS only if every check passes.

Exit code from `validate.py`: 0 for PASS or WARN, 1 for FAIL, 2 when
the output folder itself cannot be read at all.

### 1. Metadata present and real

Measured: `metadata.json` exists, parses as JSON, and its `dry_run`
field is `false`.

| Result | Condition |
| --- | --- |
| Pass | File exists, parses, `dry_run` is false |
| Fail | File missing or unparsable, or `dry_run` is true |

A dry run proves the command plan only. It is never acceptance
evidence.

### 2. Frames extracted

Measured: number of image files in the work folder at
`scene/images/`, or `frames_extracted` in metadata when the work
folder is not supplied. At the default 2 frames per second, 50 frames
is about 25 seconds of video, the minimum that gives COLMAP enough
overlap for a small scene.

| Result | Condition |
| --- | --- |
| Pass | 50 or more frames |
| Warn | 20 to 49 frames, or the count cannot be verified |
| Fail | Fewer than 20 frames |

### 3. COLMAP registration rate

Measured: registered images divided by extracted frames, times 100.
Registered images are counted from the COLMAP model at
`scene/sparse/0/images.bin` in the work folder when present (the
binary model is COLMAP's default; its first eight bytes are the
registered image count as a little-endian unsigned 64-bit integer,
which a standard library script reads directly), or from
`scene/sparse/0/images.txt` for a text model, or taken
from `registered_images` / `registration_rate` in metadata.

| Result | Condition |
| --- | --- |
| Pass | 90 percent or more registered |
| Warn | 75 to 89.9 percent, or the rate cannot be verified |
| Fail | Below 75 percent |

Below 75 percent the sparse model is missing whole parts of the
capture path. The trained result cannot be trusted to cover the scene.

### 4. Training completion

Measured: `iterations` in metadata, plus the stage timings in
`stage_durations_seconds`. The stages `colmap_mapper`, `fastergs_train`,
`tsdf_mesh`, and `collision` must each be present with a
duration greater than zero.

| Result | Condition |
| --- | --- |
| Pass | 30,000 iterations and all four stages present and timed |
| Warn | 7,000 to 29,999 iterations, all four stages present and timed |
| Fail | Under 7,000 iterations, or any of the four stages missing or timed at zero |

30,000 is the Phase 1 default and the value the plan's example
commands use. 7,000 is the usual early checkpoint in Gaussian
splatting training; below it the splat and mesh are not converged
enough to judge.

### 5. Run time

Measured: sum of all values in `stage_durations_seconds`, in seconds.

| Result | Condition |
| --- | --- |
| Pass | Greater than zero and 4 hours (14,400 seconds) or less |
| Warn | Over 4 hours and 8 hours (28,800 seconds) or less |
| Fail | Over 8 hours, or no timings at all |

Four hours is a generous budget for one room to building scale scene
at 30,000 iterations on a 4060 Ti. Over 8 hours means something is
wrong with the capture size, the resolution setting, or the machine,
and the run should be investigated rather than accepted.

### 6. Splat sanity (visuals/scene.ply)

Measured: the file exists, starts with a valid PLY header, and the
header's vertex count is the Gaussian count. File size is a supporting
signal only; the header count is the measurement.

| Result | Condition |
| --- | --- |
| Pass | Valid PLY, 50,000 or more Gaussians |
| Warn | Valid PLY, 10,000 to 49,999 Gaussians |
| Fail | File missing, not a valid PLY, or under 10,000 Gaussians |

### 7. Mesh sanity (geometry/high_quality_mesh.ply)

Measured: the file exists, starts with a valid PLY header, and the
header gives vertex and face (triangle) counts. Since Phase 6 this
PLY is the retained conversion source for the primary GLB (check
12), a supporting record rather than the primary mesh. If the PLY
is missing but the GLB is present, this check warns instead of
fails; the bands below are otherwise unchanged.

| Result | Condition |
| --- | --- |
| Pass | Valid PLY, 10,000 or more vertices and 5,000 or more faces |
| Warn | Valid PLY, 1,000 to 9,999 vertices or 500 to 4,999 faces; or PLY missing while the Phase 6 GLB is present |
| Fail | File missing (and no GLB), not a valid PLY, under 1,000 vertices, or under 500 faces |

These are sanity floors, not quality scores. A mesh can clear them
and still look wrong. That is what the human visual check is for.

Phase 7 cross-check (branch `phase7-cleanup`, commit 086bfb3,
verified against its code): metadata's top level `mesh_cleanup`
record states `vertices_after` and `faces_after` for the mesh file
in the output folder on a run where cleanup ran. When the record is
present, not skipped, and those counts are non-null, they must
equal this check's PLY header counts; a disagreement warns, the
same treatment as the Phase 4 summary cross-check. A skipped record
(a dry run, counts null) grades nothing, and the key is never
required.

### 8. Collision mesh presence

Measured: `geometry/collision_mesh.glb` exists and starts with the
binary glTF header (magic `glTF`, version 2). The companion
`geometry/scene.voxel.json` must exist and parse as JSON.

| Result | Condition |
| --- | --- |
| Pass | Collision GLB valid and at least 1,024 bytes, voxel JSON present and valid |
| Warn | Collision GLB valid but under 1,024 bytes, or voxel JSON missing or invalid |
| Fail | Collision GLB missing, or its header is not binary glTF version 2 |

Presence and format only. Walkability is a separate question, and for
the demo footage it is not a fair test. See the next section.

### 9. Segmentation

Rewritten 2026-11-29 for Phase 3's shipped shape (branch
`phase3-vcar`, commits aa9f015 and 641f760, verified against its
`orchestrator.py`). The Phase 1 era version of this check counted
any PLY in the folder and warned when empty; that is superseded.

What VCAR is, from the Phase 3 chat's source confirmed report: VCAR
has NO automatic all object segmentation. Every object needs a
prompt (text, points, or box, on a training view), its interactive
programs are human driven, and its only non-interactive entry point
is its LERF-OVS batch runner, which also needs its SAM3 service
already running, started by hand. So this check grades ONLY the
objects the run was configured to segment. It never grades whether
all objects in the scene were found; no such claim exists to grade.

Measured: metadata's top level `segmentation` object (`enabled`,
`config`, `data_root`, `api_url`, `outputs`, `summary`), plus the
folder itself. On a run with segmentation requested, the folder
must hold `object_<object_name>.ply` for each configured object and
`lerf_ovs_summary.csv`, and every path in the metadata `outputs`
list must exist.

| Result | Condition |
| --- | --- |
| Pass | `enabled` is false (not requested; the empty folder is by design and this check is not applicable), or `enabled` is true with at least one `object_*.ply`, every listed output present, and `lerf_ovs_summary.csv` present |
| Warn | No `segmentation` key in metadata at all (a pre Phase 3 run) and the folder exists but is empty |
| Fail | Folder missing, or `enabled` is true with no `object_*.ply`, a listed output missing, or the summary CSV missing |

Scope: this check applies to the flat Phase 1 pipeline shape only.
Phase 3's input contract is a VCAR data root model directory per
scene, not `visuals/scene.ply`; a chunked H3DGS run has no VCAR
ready model, so segmentation is excluded from the planned chunked
profile (see the H3DGS section, point 4).

Untested, stated by Phase 3 and repeated here: VCAR has never been
run for real (no 4060 Ti machine is set up), and whether a FasterGS
trained model loads in VCAR's runner unchanged is unproven. A real
run acceptance pass for segmentation is therefore not achievable on
any current machine; this check grades the output contract only.

### 10. Peak video memory (VRAM)

Measured: the exact Phase 2 shape, confirmed by the Phase 2 chat on
2026-11-29 (branch phase2-vram, commit 3e61d42). Metadata carries ONE
top level key, `vram`, whose value is an object: `stage` (always
`fastergs_train`, the only stage monitored), `available` (true or false),
`peak_mib` (integer or null, the largest nvidia-smi memory.used in
mebibytes during training), `samples`, `nvidia_smi_bin`,
`poll_interval_seconds`, and `unavailable_reason` (string or null).
The card is an RTX 4060 Ti with 16 GB, which is 16,384 MiB.

| Result | Condition |
| --- | --- |
| Pass | `available` is true, `peak_mib` reported, 15,000 MiB or less |
| Warn | `available` is false (any reason, including a dry run), or no `vram` key at all, or 15,001 to 16,384 MiB |
| Fail | `peak_mib` over 16,384 MiB |

`available` false by itself is never a failure. Phase 2 semantics:
monitoring can be unavailable (no nvidia-smi, or a dry run) while the
pipeline itself succeeds, so the harness warns and names the
`unavailable_reason`. Over the physical card size fails because the
number cannot be a true peak for this card, or the run needed memory
the target machine does not have. Older spellings (`vram_peak_mb`,
`peak_vram_mb`) are still accepted for pre Phase 2 metadata files.

Scope note, added 2026-11-29 from the Phase 2 follow-on note: the
bands above judge the one signal Phase 2 actually ships, a single
whole training stage peak at 1.0 second polling. They are not the
Phase 2b design thresholds. The richer signal Phase 2b proposes
(peak during densification specifically, the iteration and Gaussian
count at the peak, the frame count beside the reading, separate
training and mesh extraction peaks, 80 percent and 92 percent green,
amber, and red bands, and a "needs H3DGS" judgement that requires a
pattern across 2 or more real captures) is not present in
`phase2-vram`, is not evaluable from the `vram` key alone, and is
not checked by this harness. It is a future extension that needs
David's approval and new metadata fields first. No real measured
peak exists yet on either side: there has been no 4060 Ti run.

### 11. Phase 4 quality gate

Measured: the top level `quality_checks` object Phase 4 writes (see
"Dependency on Phase 4" above for its exact layout).

| Result | Condition |
| --- | --- |
| Pass | `passed` is true |
| Warn | No `quality_checks` key (a pre Phase 4 run), or `skipped` is true, or `passed` is null without skipped |
| Fail | `passed` is false; the verdict names the failed Phase 4 checks |

Third follow on (Phase 4 commit 86c743f): no new check and no
renamed key. Inside `high_quality_mesh_ply`, the measured data
gains `cleanup_vertices_after`, `cleanup_faces_after`, and
`cleanup_cross_check` (one of match, mismatch, skipped, not_run),
and the summary gains `mesh_cleanup_counts_match` (true, false, or
null when the cross-check did not run; summary keys now total
seventeen). In a merged run Phase 4 fails that check when the mesh
file counts differ from Phase 7's cleanup after counts, which
fails the run through the gate here as usual. Check 7 reads the
match verdict as a record: false counts as a disagreement and
warns, on top of this harness's own identical cross-check against
the cleanup record. Metadata from earlier Phase 4 commits simply
lacks the key, which changes nothing.

Second follow on (Phase 4 commit fa51db4, verified against its
code): a sixth check, `high_quality_mesh_glb`, inserted third,
grades Phase 6's primary mesh GLB against the same floors as the
PLY check plus an exact GLB to PLY count cross-check. It is
unconditional and never skipped. New summary keys:
`mesh_glb_vertex_count`, `mesh_glb_triangle_count`,
`mesh_glb_size_bytes`, and `mesh_counts_match` (true, false, or
null when either file could not be read). Check 12 cross-checks
the two counts and the match verdict against its own GLB reading;
a disagreement warns. The gate needs no change: the new entry
flows through the generic `passed` is False filter like the
others.

Follow on (Phase 4 commit 8d568a1, verified against its code):
`quality_checks` gained a fifth check, `segmentation_outputs`,
conditional on Phase 3's segmentation. Per check entries now also
carry `skipped`. When segmentation was not enabled, that check
records `passed` null and `skipped` true, and counts toward neither
pass nor fail; the gate here treats it exactly that way (never a
failure, excluded from the ran count, named as skipped in the
detail). New threshold key: `quality_min_segment_gaussians` = 1.
New summary keys: `segmentation_enabled`,
`segmentation_expected_objects`, `segmentation_present_objects`;
check 9 cross-checks the two counts against the folder (fewer
present than expected, or a count that disagrees with the folder,
fails). The top level verdict rule is unchanged.

How the two threshold sets relate, stated plainly so neither is
misread as the other. Phase 4's thresholds are the in pipeline
minimum floor, and the pipeline itself fails the run below them:
registered fraction 0.5, mesh vertices 1,000, mesh faces 1,000,
Gaussians 10,000, collision mesh 1,024 bytes. This document's
criteria are acceptance criteria, and are stricter for a pass:
registration pass at 0.90 (warn under it, fail under 0.75),
Gaussians pass at 50,000, mesh pass at 10,000 vertices and 5,000
faces. One place where the floor is stricter than this document's
own fail line: mesh faces, where Phase 4 fails a run under 1,000
faces while check 7 alone would only warn from 500. The gate rule
above resolves that in the safe direction: a run Phase 4 failed is
a fail here, whatever the individual file checks say. Both sets are
reasoned defaults, not tuned on a real capture; Phase 4 says the
same about its own thresholds.

### 12. Primary mesh GLB (Phase 6)

Added 2026-11-29 for Phase 6's fixed contract (branch
`phase6-glb`, chat ef02ac0b): a `mesh_to_glb` stage after export
converts the extracted PLY to `geometry/high_quality_mesh.glb` with
a standard library only converter inside `orchestrator.py`, and the
GLB becomes the primary faithful mesh. The PLY is retained beside
it as the lossless conversion source. Metadata: `outputs` gains
`high_quality_mesh_glb` and `high_quality_mesh_ply`, and
`outputs.high_quality_mesh` points at the GLB; stage timings gain
`mesh_to_glb` (the runtime check sums all stages, so it is included
automatically).

Measured: the GLB's structure and counts. A valid file has the
`glTF` magic, version 2, a declared length equal to the file size,
a JSON chunk first and a BIN chunk second. Vertex and face counts
come from the accessors named by the first mesh primitive (POSITION
count, and indices count divided by 3), and are graded on the same
bands as check 7. Because the conversion is lossless by contract,
the GLB counts must equal the retained PLY's header counts exactly.

| Result | Condition |
| --- | --- |
| Pass | Valid GLB structure, counts at or above the check 7 pass bands, and counts matching the PLY (see the parity rule below) |
| Warn | GLB missing on a run whose metadata shows no Phase 6 indication (a pre Phase 6 run), or counts in the check 7 warn bands |
| Fail | GLB missing on a Phase 6 indicated run (metadata carries `high_quality_mesh_glb` or a `mesh_to_glb` timing), invalid GLB structure, counts under the check 7 fail floors, or counts differing from the PLY under the parity rule (conversion parity broken) |

Parity rule, with Phase 6's one qualification (their decision,
point 3, as shipped at 527db39): vertex counts must always be equal
exactly, since the converter never welds or reorders vertices. Face
counts must be equal for a triangle mesh, which is what TSDF fusion
produces and therefore what every real pipeline run holds. The only exception is a PLY containing non-triangle
faces: the converter fan-triangulates those in place, so the
expected GLB triangle count is the sum over faces of (face size
minus 2). This harness computes that expectation when the PLY is
ASCII and its face lines can be read; a binary PLY with
non-triangle faces cannot be distinguished from a broken conversion
by header counts alone and would fail parity for human review,
which is the safe direction. Phase 6 verified the triangle case on
real public meshes (Lucy100k and Wuson, counts exact, the first
also read back independently through Assimp). One known
difference between the two GLB graders, recorded for merge time
(Phase 6's ack, 2026-11-29): Phase 4's `high_quality_mesh_glb`
check keeps the flat exact equality rule, so the ASCII
non-triangle case that passes here on a computed expectation
surfaces as a failure there, and therefore fails the run through
check 11's gate. Both graders fail safe, neither passes a wrong
count silently, and neither is affected on real TSDF output, which
is triangles. Not a conflict to resolve now; a merge that ever
feeds non-triangle meshes to the pipeline should reconcile the
two rules deliberately.

Ordering note for a merged run, recorded 2026-11-29 from both
branches' code: Phase 7's cleanup rewrites the output PLY after
export and before collision, and Phase 6's conversion reads the
output PLY after export and before collision. Both stages sit in
the same slot, so in a merged pipeline cleanup must run BEFORE
`mesh_to_glb` for the parity rule above to hold; if conversion ran
first, the GLB would hold the pre cleanup mesh and parity would
break with neither file wrong. That ordering is a merge decision
under David's gate; this is the order the grader assumes, stated
here so the merge can be checked against it.

## Known limits of the demo footage

The demo footage is an outdoor drone flight (DJI Mini 4 Pro, published
SplatScene sample). The pipeline's collision stage is written for
interiors: splat-transform is seeded at `0,1.6,0` (eye height at the
origin, a point inside a room) and carves navigable space out of the
voxel grid from that seed.

Fair expectations for a demo footage run:

1. Frame extraction, COLMAP, training, mesh extraction, and splat
   export are all fair to judge at the full thresholds above. Outdoor
   flight with good forward overlap is a normal COLMAP workload.
2. Collision mesh PRESENCE and FORMAT are fair to judge (check 8).
   Collision mesh WALKABILITY is not. There is no room, no floor at
   the seed point, and no interior navigable volume in an aerial
   outdoor scene. A carved result that looks odd, or a cluster filter
   that keeps an unexpected connected component, does not by itself
   fail the demo run. Walkability acceptance waits for a real
   interior iPhone capture.
3. Segmentation is not part of the demo expectation. A demo run
   without segmentation requested records `enabled` false and the
   empty folder passes as not applicable (check 9). A demo run with
   segmentation requested would need hand written prompts and a
   hand started SAM3 service, and VCAR has never run for real yet.
4. Scale is uncalibrated. A drone flight carries no reliable metre
   scale for this pipeline, so voxel size (0.05) and seed height
   (1.6) are nominal numbers for the demo, not physical claims.
5. Nothing about the demo run proves the interior use case. The plan's
   success criteria (walkable collision mesh with no major holes in
   navigable areas, segmented objects that can be isolated, clean
   import into Blender and Unreal Engine) still require a real
   interior iPhone 15 Pro Max capture on the 4060 Ti machine.

## Human checks (required for acceptance, not in the script)

A run is accepted only when the script verdict is PASS or WARN with
every warn explained, AND a human confirms all of these:

1. The high quality mesh, opened in Blender, recognisably matches the
   captured space, with no major missing surfaces in the main area.
2. The splat, opened in a PLY viewer or in Unreal Engine, recognisably
   matches the captured space and is not a cloud of floaters.
3. For an interior capture only: the collision mesh, imported into
   Unreal Engine, is walkable end to end with no major holes in
   navigable areas.
4. Both the mesh and the splat import with no errors in Blender and
   in Unreal Engine.

## How to run the harness

```
python validate.py output
python validate.py output --work-dir output-work
python validate.py output --json
```

With no `--work-dir`, the script looks for the default work folder
beside the output folder (`<output>-work`) and uses it when present.
Without any work folder, checks 2 and 3 warn as "cannot be verified"
and the rest of the verdict still stands.

## Status

1. This document and `validate.py` are Phase 5's harness, proven by
   unit tests on fixture folders, including a failing fixture.
2. The full pipeline has since been run end to end on the
   4060 Ti machine (see SETUP.md's live-run record). This harness's
   own graded run against the demo capture, and any parameter
   tuning that follows from it, are recorded here when they happen.
3. Dependencies settled: Phase 2's `vram` object (check 10),
   Phase 4's `quality_checks` object (check 11), and Phase 3's
   segmentation contract (check 9) are all integrated at their
   exact shipped layouts. Still open: everything about the H3DGS
   path (see its section), which waits on David's ruling and the
   mesh experiment.
