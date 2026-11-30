# splat2world Usage (Phase 1 pipeline, Phase 4 quality checks)

The orchestrator takes an iPhone video, or a folder of images, and
runs the whole pipeline in order: frame extraction (video only), COLMAP,
Gaussian Opacity Fields training, Gaussian Opacity Fields mesh extraction,
splat-transform collision generation, and (Phase 4) quality checks on the
real outputs. One command, no manual steps
between stages. If any stage fails, or any tool is missing, or any quality
check fails, the run stops
and says so. It never substitutes another tool.

## Quick start

### 1. Dry run first

A dry run prints the exact command for every stage, in order, without
running any of them, and writes the output layout and a metadata file so
you can inspect what a real run would do. It does not check that the
tools are installed: tool checks happen at the start of a real run, which
stops immediately and names any tool that is missing. Always do a dry run
first on a new machine or a new scene, to check the paths and settings.

```
python orchestrator.py --input capture.mov --output-dir output --gof-dir /path/to/gaussian-opacity-fields --dry-run
```

Read the printed commands. They show the paths, iteration count, and
settings the real run will use.

### 2. Real run on a video

```
python orchestrator.py --input capture.mov --output-dir output --gof-dir /path/to/gaussian-opacity-fields
```

This extracts frames from the video at 2 frames per second (the default
`--fps`), runs COLMAP on them, trains for 30,000 iterations (the default
`--iterations`), extracts the mesh, and builds the collision mesh. Training
is the long stage. Expect it to take a while on a 4060 Ti; the orchestrator
prints each stage as it starts so progress is visible.

### 3. Real run on an image folder

```
python orchestrator.py --input ./photos --output-dir output --gof-dir /path/to/gaussian-opacity-fields --matcher exhaustive
```

When the input is a folder, there is no frame extraction step; COLMAP works
on the images directly. The exhaustive matcher compares every image against
every other image, which suits a set of separate photos. For frames pulled
from a video, the default sequential matcher is the right choice, because
neighbouring frames are the ones that overlap.

## Options

Every option, with its default and what it means in plain English:

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | (required) | The video file to process, or the folder of images to process. A file is treated as video; a folder is treated as images. |
| `--output-dir` | (required) | The folder the results are written to, in the layout shown below. Created if it does not exist. |
| `--gof-dir` | (required) | The path to your clone of the Gaussian Opacity Fields repository. The orchestrator runs its `train.py` and `extract_mesh.py` from there. |
| `--iterations` | `30000` | How many training steps Gaussian Opacity Fields runs. More steps generally mean a cleaner splat and mesh, and a longer run. The mesh is extracted at this same iteration count. |
| `--resolution` | `2` | Image downscale factor for training. `2` trains on images at half size in each dimension. A higher number means smaller images, less video memory, faster training, and less fine detail. Raise this if the 16 GB card runs out of memory. |
| `--fps` | `2.0` | Frames per second pulled from a video input. More frames give COLMAP more overlap to work with and make training slower. Ignored when the input is an image folder. |
| `--seed-pos` | `0,1.6,0` | A point inside the walkable space, as `x,y,z`, used twice: to keep the part of the scene connected to that point, and as the starting point for carving out walkable space for the collision mesh. `1.6` is eye height, in metres, at the origin. Move it if your scene's walkable area is not near the origin. |
| `--voxel-size` | `0.05` | Edge length of the collision voxels, in world units (metres at normal scene scale). Smaller voxels follow the geometry more closely and produce larger files and slower collision generation. |
| `--collision-mesh` | `smooth` | The style of collision mesh. `smooth` builds a smoothed marching-cubes mesh. `faces` builds a watertight mesh whose faces match the voxel grid exactly. |
| `--matcher` | `sequential` | How COLMAP pairs images. `sequential` pairs each image with its neighbours, which is right for video frames. `exhaustive` pairs every image with every other image, which is slower and right for a folder of separate photos. |
| `--work-dir` | `<output-dir name>-work`, beside the output folder | Scratch folder for the COLMAP scene (images, database, sparse model) and the Gaussian Opacity Fields model. Kept outside the output folder so the results stay clean, and kept after the run so a failure can be inspected. |
| `--quality-min-registered-fraction` | `0.5` | Phase 4: the smallest fraction of extracted frames COLMAP may register for the run to pass. At least half must register; a healthy run at the default frame rate registers nearly all of them. |
| `--quality-min-mesh-vertices` | `1000` | Phase 4: the smallest vertex count the high-quality mesh may have. A room-scale mesh has many thousands; under 1000 is a degenerate extraction. |
| `--quality-min-mesh-faces` | `1000` | Phase 4: the smallest face count the high-quality mesh may have, for the same reason as the vertex floor. |
| `--quality-min-gaussians` | `10000` | Phase 4: the smallest Gaussian count the trained splat may have. A full training run produces hundreds of thousands; under 10000 means training was truncated or the scene collapsed. |
| `--quality-min-collision-mesh-bytes` | `1024` | Phase 4: the smallest size, in bytes, the collision mesh GLB may have. A GLB holding real geometry is at least several kilobytes; under 1024 bytes it holds no real geometry. |
| `--quality-min-segment-gaussians` | `1` | Phase 4: the smallest Gaussian count a per-object segmentation PLY may have. A segment can legitimately be far smaller than the whole scene, so the whole-scene floor does not apply; the only floor is at least one Gaussian, because a segment with zero is an empty shell. Only used when segmentation was enabled for the run. |
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. Quality checks are recorded as skipped in a dry run, because no outputs were produced. |

## Output layout

A completed run writes this layout under the `--output-dir` folder:

```
output/
├── geometry/
│   ├── high_quality_mesh.ply
│   ├── collision_mesh.glb
│   ├── scene.voxel.json
│   └── scene.voxel.bin
├── visuals/
│   └── scene.ply
├── segmentation/
│   (reserved, empty in Phase 1)
└── metadata.json
```

What each output is for:

| File | What it is | What it is for |
| --- | --- | --- |
| `geometry/high_quality_mesh.ply` | The mesh extracted from the trained Gaussian Opacity Fields model | The geometry source of truth. Edit it in Blender. It is the reference the collision and gameplay geometry should match. |
| `geometry/collision_mesh.glb` | The collision mesh built by splat-transform (its `.collision.glb` output, renamed) | Unreal Engine collision. Import it as the static collision for the scene so a player can walk through the space and collide with walls and objects. |
| `geometry/scene.voxel.json` and `geometry/scene.voxel.bin` | The voxel data the collision mesh was built from, kept as a pair | Raycast and broad-phase collision queries, and rebuilding the collision mesh at a different setting without re-running the whole pipeline. The two files belong together; keep both. |
| `visuals/scene.ply` | The trained Gaussian splat, the point cloud file from the trained model | Photoreal visual appearance in Unreal Engine, rendered through NanoGS or StarLightGS. This is what the scene looks like; it is not used for collision or gameplay geometry. |
| `segmentation/` | An empty folder in Phase 1 | Reserved for per-object splat files in Phase 3, when segmentation is added. |
| `metadata.json` | A record of the run | What was run, with which settings, and what it produced: input, parameters, stage timings, and (Phase 4) the full quality check results under the `quality_checks` key. Check this first when comparing two runs, and first when a run fails. |

The split that matters: the mesh is the truth for geometry and collision,
the splat is the truth for appearance. The hybrid output keeps both, rather
than asking one format to do both jobs.

## Quality checks (Phase 4)

After the collision mesh is exported, the orchestrator checks the files it
actually produced, prints one PASS or FAIL line per check, and records
everything in `metadata.json` under the single top-level key
`quality_checks`. That key is the only top-level key Phase 4 adds; the
Phase 2 video memory work uses its own separate key.

The five always-on checks are:

| Check | What is measured | Pass rule (default) |
| --- | --- | --- |
| `colmap_registered_fraction` | Images registered in the COLMAP sparse model (`sparse/0/images.bin`, or `images.txt` in a text model) divided by images in the scene images folder | Fraction at least `0.5` |
| `high_quality_mesh_ply` | `geometry/high_quality_mesh.ply` exists, is non-empty, parses as a PLY file, and its header vertex and face counts; plus, when the Phase 7 cleanup stage ran, an exact cross-check of those counts against the cleanup record's after counts | At least `1000` vertices and at least `1000` faces; and, when cleanup ran, the file counts equal the cleanup record's `vertices_after` and `faces_after` exactly |
| `high_quality_mesh_glb` | `geometry/high_quality_mesh.glb` (the primary mesh, from the Phase 6 conversion stage) exists, is non-empty, is a valid GLB container, and its accessor vertex and triangle counts; plus an exact cross-check against the PLY counts | At least `1000` vertices and at least `1000` triangles, and the GLB counts equal the PLY counts exactly |
| `splat_gaussian_count` | `visuals/scene.ply` exists, parses as a PLY file, and its header vertex count (each vertex is one Gaussian) | At least `10000` Gaussians |
| `collision_mesh_glb` | `geometry/collision_mesh.glb` exists, its size in bytes, and its binary glTF header (magic bytes, version 2, declared length matching the file size) | At least `1024` bytes and a valid header |

The GLB cross-check is exact because the Phase 6 converter never adds,
removes, or reorders vertices, and the extracted mesh is a triangle mesh:
a GLB whose counts differ from the retained PLY was not converted from
this run's PLY. The conversion stage itself is Phase 6, on its own branch;
this branch carries only the check, reading the GLB layout the converter
writes (first mesh primitive, POSITION and index accessors). On a Phase 4
only run there is no conversion stage, so this check fails there by
design; it is written for the merged pipeline, where the stage always runs.

The cleanup cross-check inside `high_quality_mesh_ply` works the same
way: the Phase 7 cleanup stage rewrites the exported PLY in place and
records the exact counts it left behind. When the merged pipeline hands
that record to the quality checks, a mesh file whose counts disagree
with the record fails the check, because either the cleaned file is not
the file that was exported or something rewrote it after cleanup. When
cleanup was disabled or skipped, or no record is handed over (as on this
branch alone), the cross-check records itself as skipped or not run and
has no effect on the result. The measured data shows the outcome as
`cleanup_cross_check` (`match`, `mismatch`, `skipped`, or `not_run`),
and the summary carries `mesh_cleanup_counts_match` (true, false, or
null when the cross-check did not run).

Plus one conditional check:

| Check | When it runs | What is measured | Pass rule (default) |
| --- | --- | --- | --- |
| `segmentation_outputs` | Only when segmentation was enabled for the run (the Phase 3 stage's `--segment`) | For every object named in the VCAR prompt configuration, `segmentation/object_<object_name>.ply` exists, is non-empty, and parses as a PLY; plus `segmentation/lerf_ovs_summary.csv` exists and is non-empty | Every configured object present, each with at least `1` Gaussian, and the summary present |

When segmentation was not enabled, `segmentation_outputs` records itself
with `passed: null` and `skipped: true`. An empty `segmentation/` folder
on a run without segmentation is not a failure, and a skipped check counts
toward neither the passes nor the failures in the overall result. The
segmentation stage itself is Phase 3, on its own branch; this branch
carries only the check, reading the same configuration rows and the same
output names the stage uses, so in a Phase 4 only run the check is always
skipped.

Every threshold is a named setting (see the options table above), with its
reasoning written in `orchestrator.py` next to the setting. No threshold is
a bare number inside a check.

Inside `quality_checks` you get: `passed` (true, false, or null when
skipped), `skipped` and `reason`, `thresholds` (every threshold in force),
`checks` (one entry per check with `name`, `passed`, `skipped`, `measured`,
`thresholds`, and a plain `detail` sentence), and `summary` (the headline
counts: registered and extracted images and their fraction, mesh vertex
and face counts, the mesh GLB vertex and triangle counts and whether
they match the PLY exactly, Gaussian count, file sizes, and, for segmentation,
whether it was enabled and how many of the configured objects are
present). A run's quality is
readable from this alone, without opening any 3D file.

If any check fails, the run fails. The orchestrator writes `metadata.json`
with the failed checks first, then exits with an error naming every failed
check and its detail. The output files are left in place for inspection;
a failed run is never reported as a success.

In a dry run no check is run: `quality_checks` is recorded with
`skipped: true`, `passed: null`, and the reason, because a dry run produces
no outputs to check.

## What is NOT in this build

- **No VCAR segmentation stage in this branch.**
  Nothing is split into per-object splats by this branch.
  The `segmentation/` output folder stays empty here.
  The segmentation stage is Phase 3, on its own branch; this branch
  carries only the Phase 4 check of its outputs, which is skipped on
  any run where segmentation was not enabled.
- **No VRAM monitoring and no hierarchical chunking in this branch.** The orchestrator
  does not watch video memory and does not split a large scene into chunks
  for training. If a scene runs out of memory on the 16 GB card, raise
  `--resolution` and run again. Automatic chunked training is Phase 2, on
  its own branch; its metadata lives under a separate key.
- **No visual or geometric quality judgement beyond the checks.**
  The Phase 4 checks count and parse; they do not look at the scene, do
  not compare the mesh against the real space, do not judge whether a
  segmentation is correct (only that the configured files exist and
  parse), and do not prove the
  collision mesh is walkable. That validation is Phase 5.
- **No real pipeline run has been done with the Phase 4 checks yet.**
  The checks are proven by unit tests with fixture files. They have not
  yet run against a real capture on the 4060 Ti machine, because that
  machine is not set up yet.
- **No .glb conversion of the high-quality mesh yet.** The high-quality
  mesh is delivered as `high_quality_mesh.ply`, exactly as Gaussian
  Opacity Fields extracts it. Only the collision mesh is a `.glb` in
  Phase 1.
- **No Blender or Unreal automation.** The outputs are files ready to
  import. Importing them, and any manual cleanup, happens in Blender and
  Unreal as normal.
