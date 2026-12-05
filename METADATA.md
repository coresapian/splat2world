# splat2world metadata contract: output directory and metadata.json

Phase 8 (branch `phase8-metadata`). This document is the authoritative
schema for the pipeline's structured output directory and its
`metadata.json`. It was produced by auditing the metadata-writing code
in every phase worktree, not from the phase chats' summaries. Where a
key is owned by a branch that is still building (Phases 6 and 7), the
entry says so and is marked as reported, not read from code.

The merge of the phase branches must be checked against this document:
after the merge, one real run's `metadata.json` must be able to carry
every key listed here, with the types, units, and absence rules stated.

Sources, per section:

- Phase 1 base: read from `orchestrator.py` at `phase1-orchestrator`
  d76f5ed, plus the Phase 8 base fix on this branch.
- Phase 2: read from `orchestrator.py` at `phase2-vram` 3e61d42.
- Phase 3: read from `orchestrator.py` at `phase3-vcar` 641f760.
- Phase 4: read from `orchestrator.py` at `phase4-quality` 86c743f
  (the GLB check landed at fa51db4 and the cleanup cross-check at
  86c743f, both after the first audit pass at 8d568a1).
- Phase 5: read from `validate.py` and `VALIDATION.md` at
  `phase5-validation` 5874467. Phase 5 writes no metadata; it is the
  reader whose expectations this contract must satisfy.
- Phase 6: read from `orchestrator.py` at `phase6-glb` 527db39,
  which landed while this audit was in progress.
- Phase 7: read from `orchestrator.py` at `phase7-cleanup` 086bfb3,
  verified against that commit after it shipped (the section was
  first drafted from the same code while it was still uncommitted;
  the shipped shapes matched, and the exact reason strings and
  command line flags below were confirmed at the commit).
- Phase 2b: design only, no pipeline code, no metadata keys.

## Output directory layout

Created by `_make_output_layout` on every run, including dry runs:

```
output/
  geometry/
    high_quality_mesh.glb    the primary faithful mesh (Phase 6 conversion of the PLY)
    high_quality_mesh.ply    faithful mesh from TSDF depth fusion
    collision_mesh.glb       collision mesh from splat-transform
    scene.voxel.json         voxel grid written by splat-transform
    scene.voxel.bin          voxel companion data, when splat-transform writes it
  visuals/
    scene.ply                trained Gaussian splat
  segmentation/
    object_<name>.ply        per-object Gaussian subsets (Phase 3, --segment only)
    lerf_ovs_summary.csv     VCAR runner summary (Phase 3, --segment only)
  metadata.json
```

Notes against the plan's Output Specification (Section 8):

- The plan names `geometry/high_quality_mesh.glb` as the primary mesh.
  Phases 1 to 5 deliver `high_quality_mesh.ply`. Phase 6 is chartered
  to add the GLB and make it primary; see the Phase 6 section below.
- The plan's flow diagram names `segmented_objects/*.ply`; the built
  layout is `segmentation/object_<name>.ply`. The built layout wins.
- `geometry/scene.collision.glb` is a transient name: splat-transform
  writes it beside the voxel JSON and the orchestrator renames it to
  `collision_mesh.glb` in the same run. It must not appear in a
  finished output directory.
- The work directory (COLMAP scene and trained model) lives beside the
  output directory as `<output-name>-work` by default, never inside
  the output directory. It is not part of this contract.

## metadata.json: top-level keys

WARNING, the one meaning change in the whole contract: on the
Phase 1 base and on every branch except Phase 6,
`outputs.high_quality_mesh` is the path of
`geometry/high_quality_mesh.ply`. On the Phase 6 branch, and in any
merged run that includes Phase 6, the same key points at
`geometry/high_quality_mesh.glb` instead. The key name does not
change; its value's file type does. Any consumer written against
the Phase 1 meaning (quality checks and validation are the obvious
ones) will silently read a GLB path after such a merge unless it
switches to `outputs.high_quality_mesh_ply` for the PLY. See the
Phase 6 section for the full record.

Every key below is written by exactly the branches named. A key owned
by another phase branch is absent from a run whose branch does not
include that phase, until the branches are merged. "Always" means
every run of that branch, real or dry, writes the key.

### Phase 1 base keys (branch phase1-orchestrator, plus Phase 8 fix)

| Key | Type | Unit / meaning | Absence rule |
| --- | --- | --- | --- |
| `input` | string | path of the input video file or image folder, as given | always |
| `dry_run` | boolean | true when no stage ran | always |
| `iterations` | integer | FasterGS training iterations requested | always |
| `trainer` | string | always `"FasterGS"`: the trainer that produced the splat | always |
| `mesh_route` | string | how the high-quality mesh was produced: TSDF depth fusion (gsplat rendered depths, Open3D ScalableTSDFVolume) | always |
| `image_scale_factor` | number | training image scale factor for the Colmap dataset (`0.5` = half size). Replaces the pre-FasterGS `resolution` key | always |
| `depth_opacity_threshold` | number | TSDF stage opacity mask threshold | always |
| `tsdf_voxel_length` | number | TSDF stage voxel length setting (`0.0` = derived from scene extent) | always |
| `fps` | number | frames per second extracted from video inputs (ffmpeg `fps=` filter). Phase 8 fix: the base used this parameter but never recorded it before this branch | always (Phase 8 and later; absent in pre Phase 8 files) |
| `seed_pos` | string | collision seed point, `"x,y,z"` in metres, the splat-transform `--seed-pos` value. Default `"0,1.6,0"` (eye height, for interiors). This is the plan's seed point, and it is recorded | always |
| `voxel_size` | number | collision voxel size, metres | always |
| `collision_mesh` | string | `"smooth"` or `"faces"` | always |
| `matcher` | string | `"sequential"` or `"exhaustive"` (COLMAP matcher) | always |
| `stage_durations_seconds` | object | stage name to elapsed seconds (number). See stage list below | always; on dry runs every value is 0.0 |
| `total_duration_seconds` | number | sum of `stage_durations_seconds`. Phase 8 fix | always (Phase 8 and later) |
| `gaussian_count` | integer or null | number of Gaussians: the vertex count of `visuals/scene.ply`, read from its PLY header after export. Phase 8 fix: before this branch the base wrote no Gaussian count at any level | null on dry runs; absent in pre Phase 8 files |
| `mesh_vertex_count` | integer or null | vertex count of `geometry/high_quality_mesh.ply`, from its PLY header. Phase 8 fix | null on dry runs; absent in pre Phase 8 files |
| `mesh_triangle_count` | integer or null | the plan's mesh triangle count: the face count of `geometry/high_quality_mesh.ply`. Each PLY face in the TSDF mesh is one triangle. Phase 8 fix | null on dry runs; absent in pre Phase 8 files |
| `mesh_face_count` | integer or null | the same number as `mesh_triangle_count`, under the name Phase 4's summary and Phase 5's grader already use. Both names are always written together with equal values | null on dry runs; absent in pre Phase 8 files |
| `outputs` | object | short name to absolute path string. Base keys: `high_quality_mesh`, `collision_mesh`, `scene_splat`, `voxel_json`, `metadata` | always |
| `output_dir` | string | absolute path of the output directory | always |

Not recorded by any branch, by design: the work directory path, the
NeRFICG checkout path, and the tool binary names (except
`vram.nvidia_smi_bin`). These are machine environment, not run
parameters. If a future phase needs them recorded, it adds them as new
keys; it does not repurpose existing ones.

Stage names inside `stage_durations_seconds`:

| Stage | When present |
| --- | --- |
| `frame_extract` | video inputs only |
| `prepare_images` | image-folder inputs only, real runs only (a dry run's durations have no `prepare_images` key) |
| `colmap_feature_extractor` | always |
| `colmap_sequential_matcher` or `colmap_exhaustive_matcher` | always, per `matcher` |
| `colmap_mapper` | always |
| `colmap_image_undistorter` | always |
| `fastergs_train` | always |
| `tsdf_mesh` | always |
| `vcar_segmentation` | Phase 3 branch, only when segmentation is enabled |
| `collision` | always |
| `mesh_to_glb` | Phase 6 branch, real and dry runs (0.0 on dry runs) |
| `mesh_cleanup` | Phase 7 branch, real and dry runs (0.0 on dry runs) |
| `quality_checks` | Phase 4 branch, real runs only |

The export copies (splat and mesh into the output layout) are not a
timed stage on any branch; their time is inside no duration. This is
recorded here so the gap is a decision, not an oversight.

Failure rule, all branches: if any stage fails, `run_pipeline` raises
and `metadata.json` is not written at all. The one exception is a
Phase 4 quality failure: metadata is written first, with the failed
`quality_checks`, and only then does the run raise. A missing
`metadata.json` therefore means "the run died mid-pipeline", never
"the run succeeded without a record". Closing this gap for stage
failures is base work, but it changes failure behaviour on every
branch and is deliberately not bundled into the Phase 8 fix.

### Phase 2 key (branch phase2-vram)

`vram`: object, always written on that branch, including dry runs.

| Subkey | Type | Unit / meaning |
| --- | --- | --- |
| `stage` | string | always `"fastergs_train"`: the only monitored stage |
| `available` | boolean | true when at least one sample succeeded |
| `peak_mib` | integer or null | peak graphics card memory used during `fastergs_train`, in mebibytes (MiB, 1 MiB = 1,048,576 bytes). The largest `memory.used` across graphics cards, polled with nvidia-smi. This is total card memory in use, not per-process memory. This is the plan's VRAM peak |
| `samples` | integer | number of successful samples |
| `nvidia_smi_bin` | string | the nvidia-smi binary name or path used |
| `poll_interval_seconds` | number | polling interval, seconds |
| `unavailable_reason` | string or null | why monitoring is unavailable; null when `available` is true |

Absence rules: the whole `vram` key is absent from any run whose
branch does not include Phase 2. On a dry run it is present with
`available` false, `peak_mib` null, `samples` 0, and
`unavailable_reason` `"dry_run: monitoring not run"`. The same
`available` false shape, with its own reason string, covers
nvidia-smi missing, failed, or reporting no values, and monitoring
not run. Monitoring failure never fails the pipeline; it records
`available` false and a reason, and the pipeline still succeeds.
Only `fastergs_train` is monitored: there is no VRAM record for COLMAP,
the TSDF mesh stage, segmentation, or collision on any branch, so
"VRAM peaks" in the plan is satisfied for the training stage only.
That is a recorded limitation, owned by Phase 2's charter. The
`vram` object carries no thresholds and no iteration, Gaussian
count, or frame count at peak; those were Phase 2b proposals and
are not shipped fields on any branch.

### Phase 3 keys (branch phase3-vcar)

`segmentation`: object, always written on that branch.

| Subkey | Type | Meaning |
| --- | --- | --- |
| `enabled` | boolean | whether `--segment` was given |
| `config` | string or null | VCAR prompt configuration path; null when not enabled |
| `data_root` | string or null | VCAR data root path; null when not enabled |
| `api_url` | string | VCAR API URL (default `http://localhost:8000`) |
| `outputs` | array of strings | paths of the copied `object_<name>.ply` files. Empty when not enabled. On a dry run with segmentation enabled and a readable configuration, these are the planned target paths |
| `summary` | string or null | path of `segmentation/lerf_ovs_summary.csv`; null when not enabled |

`outputs.segmentation_dir`: string, the segmentation directory path.
Added to the base `outputs` object on this branch, always.

Absence rules: `segmentation` and `outputs.segmentation_dir` are
absent from any run whose branch does not include Phase 3. The
`segmentation/` directory itself exists (empty) on every run of every
branch.

### Phase 4 key (branch phase4-quality)

`quality_checks`: object, always written on that branch. On a dry run
(or before checks run) it is the skipped form:
`{passed: null, skipped: true, reason: string, thresholds: {...},
checks: [], summary: {}}`.

On a real run: `{passed: boolean, skipped: false, reason: null,
thresholds: {...}, checks: [...], summary: {...}}`.

`thresholds`: the six quality floors in force, by configuration name:
`quality_min_registered_fraction` (number, 0 to 1),
`quality_min_mesh_vertices`, `quality_min_mesh_faces`,
`quality_min_gaussians`, `quality_min_collision_mesh_bytes`,
`quality_min_segment_gaussians` (all integers).

`checks`: one entry per check, each
`{name, passed (boolean or null), skipped (boolean), measured,
thresholds, detail (string)}`. Six checks, in written order:
`colmap_registered_fraction`, `high_quality_mesh_ply`,
`high_quality_mesh_glb`, `splat_gaussian_count`, `collision_mesh_glb`,
`segmentation_outputs`. The `segmentation_outputs` check is skipped
(`passed` null) when segmentation was not enabled. Measured values
per check, as written by the code:

- `colmap_registered_fraction`: `{extracted_images, registered_images
  (integer or null), registered_fraction (number, 0 to 1), error
  (string or null)}`
- `high_quality_mesh_ply`: `{path, size_bytes, format, vertex_count,
  face_count, error, cleanup_vertices_after, cleanup_faces_after,
  cleanup_cross_check}`, counts integer or null.
  `cleanup_cross_check` is one of `"not_run"`, `"skipped"`, `"match"`,
  `"mismatch"`: `run_quality_checks` accepts the Phase 7 cleanup
  result dict as an optional argument, and when cleanup ran
  (enabled and not skipped) the measured PLY counts must equal
  `mesh_cleanup.vertices_after` and `faces_after` exactly, or this
  check fails. On the Phase 4 branch alone no dict is supplied and
  the cross-check records `"not_run"`.
- `high_quality_mesh_glb`: `{path, size_bytes, vertex_count,
  triangle_count, ply_vertex_count, ply_face_count, counts_match,
  error}`, counts integer or null, `counts_match` boolean or null.
  The GLB is Phase 6's primary mesh: it must be a valid GLB whose
  accessor vertex and triangle counts meet the same floors as the
  PLY check (no new threshold keys; it reuses
  `quality_min_mesh_vertices` and `quality_min_mesh_faces`), and its
  counts must equal the PLY counts exactly, or this check fails.
- `splat_gaussian_count`: `{path, size_bytes, format, gaussian_count,
  error}`, count integer or null
- `collision_mesh_glb`: `{path, size_bytes, glb_version,
  glb_declared_length, error}`, integers or null
- `segmentation_outputs`: `{enabled, expected_objects (array of
  strings), files: [{object, path, size_bytes, gaussian_count,
  error}], summary_file: {path, size_bytes, error} or null}`

`summary`: flat headline counts, seventeen keys:
`colmap_extracted_images` (integer), `colmap_registered_images`
(integer or null), `colmap_registered_fraction` (number, a fraction
in [0, 1], not a percent), `mesh_vertex_count`, `mesh_face_count`,
`mesh_size_bytes`, `mesh_cleanup_counts_match` (boolean or null:
true on `"match"`, false on `"mismatch"`, null otherwise),
`mesh_glb_vertex_count`, `mesh_glb_triangle_count`,
`mesh_glb_size_bytes`, `mesh_counts_match` (boolean or null),
`gaussian_count`, `splat_size_bytes`, `collision_mesh_size_bytes`
(integers or null), and `segmentation_enabled` (boolean),
`segmentation_expected_objects`, `segmentation_present_objects`
(integers).

Contract warning: the plan-required counts exist on this branch only
inside `quality_checks` (`summary.gaussian_count`,
`summary.mesh_face_count`, and the per-check measured values). The
Phase 8 top-level counts do not replace them; after the merge both
records exist and must agree, because both are read from the same
exported PLY headers. Phase 5's grader cross-checks them and warns on
a mismatch.

Absence rule: the whole `quality_checks` key is absent from any run
whose branch does not include Phase 4.

### Phase 6 keys (branch phase6-glb, as built at 527db39)

Phase 6 changes no `_base_metadata` field and adds no top-level key.
Its whole metadata footprint is:

- `outputs.high_quality_mesh_glb`: string path of
  `geometry/high_quality_mesh.glb`.
- `outputs.high_quality_mesh_ply`: string path of the retained PLY.
- `outputs.high_quality_mesh`: repointed to the GLB path (a change to
  a Phase 1-owned key's value, agreed with Phase 5; the key name does
  not change). Readers of `outputs.high_quality_mesh` must therefore
  not assume a PLY.
- `stage_durations_seconds.mesh_to_glb`: number, seconds for the
  conversion stage; 0.0 on dry runs.

The converter computes vertex, face, and triangle counts but records
none of them in metadata; they are printed to the run log only. The
GLB counts are recoverable from the GLB itself (Phase 5's grader
reads them from the accessors) and, for a triangulated TSDF mesh,
equal the PLY counts. Note the converter triangulates: a PLY face
with more than three vertices becomes more than one GLB triangle,
so GLB triangle count can exceed PLY face count for polygon faces.
A run counts as Phase 6 indicated, for grading, when either the
`high_quality_mesh_glb` output key or the `mesh_to_glb` timing is
present. The layout gains `geometry/high_quality_mesh.glb`, which
becomes the primary faithful mesh; the PLY is retained beside it.

### Phase 7 key (branch phase7-cleanup, as built at 086bfb3)

`mesh_cleanup`: object, always written on that branch. Cleanup runs
in place on the exported `geometry/high_quality_mesh.ply`, after the
export copy and before the Phase 6 conversion in the agreed merged
order, and never touches `visuals/scene.ply`. The file is rewritten
only when something was actually removed.

On a real run with cleanup enabled:
`{enabled: true, skipped: false, reason: null, vertices_before,
faces_before, vertices_after, faces_after, outlier_vertices_removed,
outlier_faces_removed, small_component_vertices_removed,
small_component_faces_removed, components_before, components_after,
components_dropped_outlier, components_dropped_small, thresholds:
{outlier_sigma, min_component_vertices, min_component_fraction}}`.
All counts are integers; the removed and dropped counts are never
null. Defaults: outlier sigma 5.0, minimum component vertices 10,
minimum component fraction 0.01, from the configuration settings
`cleanup_outlier_sigma`, `cleanup_min_component_vertices`,
`cleanup_min_component_fraction`, set by the command line flags
`--cleanup-outlier-sigma`, `--cleanup-min-component-vertices`, and
`--cleanup-min-component-fraction`, and gated by `cleanup_enabled`
(command line `--no-cleanup`).

Skipped forms, with their exact `reason` strings: on a dry run,
`reason` is `"dry_run: cleanup not run"` and `enabled` still
reflects the configuration (false only when `--no-cleanup` was also
passed); with cleanup disabled, `reason` is `"cleanup disabled"`
and `enabled` is false; and when `_base_metadata` is called with no
cleanup result at all, the defensive default has `reason`
`"cleanup not run"`. In every skipped form, `vertices_before`,
`faces_before`, `vertices_after`, `faces_after`, `components_before`,
and `components_after` are null and the removed and dropped counts
are 0. `reason` is null only when a real cleanup ran.
`stage_durations_seconds.mesh_cleanup` is also always written on
that branch (0.0 on dry runs).

Ordering consequence for the Phase 8 counts: because cleanup rewrites
the PLY in place and the Phase 8 counts are read from the exported
files at the end of the run, the top-level `gaussian_count`,
`mesh_vertex_count`, and `mesh_triangle_count` describe the cleaned
mesh in a merged pipeline, and must equal `mesh_cleanup.vertices_after`
and `mesh_cleanup.faces_after` when cleanup was enabled. The
pre-cleanup numbers survive only in `mesh_cleanup` itself: Phase 4's
checks also run after cleanup, so their measured counts are
post-cleanup too.

## What Phase 5's grader reads (reader contract)

`validate.py` reads, by exact name: `dry_run`, `iterations`,
`stage_durations_seconds` (requiring `colmap_mapper`,
`colmap_image_undistorter`, `fastergs_train`, `tsdf_mesh`, and
`collision` to be present and above zero),
`vram` (exact Phase 2 shape), `segmentation` (`enabled`, `outputs`),
`quality_checks` (`passed`, `skipped`, `reason`, `checks`), and
`outputs.high_quality_mesh_glb`. It also searches recursively, at any
nesting level, for these numeric names: `gaussian_count`,
`mesh_vertex_count`, `mesh_face_count`, `mesh_triangle_count`,
`colmap_registered_fraction`, `colmap_extracted_images`,
`colmap_registered_images`, `frames_extracted`, `frame_count`,
`registered_images`, `registration_rate`. Writers must not rename any
of these; a rename silently downgrades the grader to file-derived
values and warnings.

## Plan compliance: Automation Layer duty 7, field by field

The plan requires `metadata.json` to contain: Gaussian count, mesh
triangle count, processing times, seed points and parameters used,
and VRAM peaks.

| Plan field | Status across branches | Where it lives |
| --- | --- | --- |
| Gaussian count | Gap in the Phase 1 base, fixed by Phase 8; also present nested on Phase 4 | top-level `gaussian_count` (Phase 8); `quality_checks.summary.gaussian_count` (Phase 4) |
| Mesh triangle count | Gap in the Phase 1 base, fixed by Phase 8; also present nested on Phase 4 as face count | top-level `mesh_triangle_count` and `mesh_face_count` (Phase 8); `quality_checks.summary.mesh_face_count` (Phase 4) |
| Processing times | Present in the base for every subprocess stage; no total before Phase 8; export copies untimed; stage-failure runs write no metadata | `stage_durations_seconds`, `total_duration_seconds` (Phase 8) |
| Seed points and parameters used | Seed point present from Phase 1 (`seed_pos`). One parameter gap: `fps` was used but not recorded, fixed by Phase 8. All other run parameters were already recorded | `seed_pos`, `iterations`, `image_scale_factor`, `fps`, `voxel_size`, `collision_mesh`, `matcher` |
| VRAM peaks | Absent from the base; supplied by Phase 2 for the training stage only | `vram.peak_mib` (Phase 2), unit mebibytes |

## Per-key absence table

One row per key. "Absent" means the key does not appear in the file
at all; "null" means the key appears with a JSON null value. Readers
must treat the two differently: absence dates the file (it predates
the owning branch), while null is a statement about that run.

| Key | Owner | Real run | Dry run | Absent when |
| --- | --- | --- | --- | --- |
| `input` | Phase 1 | string path | same | never, on any branch |
| `dry_run` | Phase 1 | false | true | never |
| `iterations` | Phase 1 | integer | same | never |
| `image_scale_factor` | Phase 1 (replaces the pre-FasterGS `resolution` key) | number | same | never |
| `seed_pos` | Phase 1 | string `"x,y,z"`, metres | same | never |
| `voxel_size` | Phase 1 | number, metres | same | never |
| `collision_mesh` | Phase 1 | `"smooth"` or `"faces"` | same | never |
| `matcher` | Phase 1 | `"sequential"` or `"exhaustive"` | same | never |
| `stage_durations_seconds` | Phase 1 | stage name to seconds | every planned stage at 0.0; no `prepare_images` key | never |
| `outputs` (base five keys) | Phase 1 | path strings | same | never |
| `output_dir` | Phase 1 | string path | same | never |
| `fps` | Phase 8 | number | same | in pre Phase 8 files |
| `total_duration_seconds` | Phase 8 | number, sum of stage durations | 0.0 | in pre Phase 8 files |
| `gaussian_count` | Phase 8 | integer, PLY header vertex count of `visuals/scene.ply` | null | in pre Phase 8 files |
| `mesh_vertex_count` | Phase 8 | integer, PLY header vertex count of the mesh PLY | null | in pre Phase 8 files |
| `mesh_triangle_count` | Phase 8 | integer, PLY header face count of the mesh PLY | null | in pre Phase 8 files |
| `mesh_face_count` | Phase 8 | integer, same value as `mesh_triangle_count` | null | in pre Phase 8 files |
| `vram` | Phase 2 | object; `peak_mib` integer or null, `available` boolean | present: `available` false, `peak_mib` null, `samples` 0, reason `"dry_run: monitoring not run"` | on any branch without Phase 2 |
| `segmentation` | Phase 3 | object; `outputs` lists copied files, `summary` path or null | present: `enabled` as configured, `outputs` planned paths or empty, `summary` null unless enabled | on any branch without Phase 3 |
| `outputs.segmentation_dir` | Phase 3 | string path | same | on any branch without Phase 3 |
| `quality_checks` | Phase 4 | object, `passed` boolean, `skipped` false | skipped form: `passed` null, `skipped` true, `checks` empty, `summary` empty | on any branch without Phase 4 |
| `outputs.high_quality_mesh_glb` | Phase 6 | string path | same | on any branch without Phase 6 |
| `outputs.high_quality_mesh_ply` | Phase 6 | string path | same | on any branch without Phase 6 |
| `stage_durations_seconds.mesh_to_glb` | Phase 6 | number, seconds | 0.0 | on any branch without Phase 6 |
| `mesh_cleanup` | Phase 7 | object, counts integers, `skipped` false when enabled | skipped form: before, after, and component counts null, removed counts 0 | on any branch without Phase 7 |
| `stage_durations_seconds.mesh_cleanup` | Phase 7 | number, seconds | 0.0 | on any branch without Phase 7 |

The whole file: `metadata.json` itself is absent when a stage fails
on any branch (see the failure rule in the Phase 1 section).

## Rules for future phases

1. Add new information as a new top-level key, or as a new subkey of
   your own phase's key. Never rename, repurpose, or delete another
   phase's key.
2. State the unit in this document for every number (seconds,
   mebibytes, metres, counts).
3. Every key needs an absence rule: when is it missing, null, or
   empty, and what must a reader conclude from that?
4. If your stage produces a file, add its path to `outputs` and its
   duration to `stage_durations_seconds` under your stage's name.
5. Update this document in the same commit as the code that changes
   the schema.
