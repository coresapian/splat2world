# splat2world Phase 1: Usage

The Phase 1 orchestrator takes an iPhone video, or a folder of images, and
runs the whole pipeline in order: frame extraction (video only), COLMAP,
Gaussian Opacity Fields training, Gaussian Opacity Fields mesh extraction,
mesh cleanup, and splat-transform collision generation. One command, no manual steps
between stages. If any stage fails, or any tool is missing, the run stops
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
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. |
| `--cleanup-outlier-sigma` | `5.0` | How far, in standard deviations, a vertex or a separate component must sit from the main body of the mesh before the cleanup stage removes it as an outlier. See the mesh cleanup section below for the exact rule. Higher is more conservative and removes less. |
| `--cleanup-min-component-vertices` | `10` | The absolute floor for the small component filter: a component (a piece of mesh joined by shared vertices) with fewer vertices than this is dropped, unless it is the largest component. See below. |
| `--cleanup-min-component-fraction` | `0.01` | The size of the largest component, as a fraction, that also sets the small component floor: a component below one percent of the largest component's vertex count is dropped. The floor used is the larger of this fraction and `--cleanup-min-component-vertices`. |
| `--no-cleanup` | off | Turn the mesh cleanup stage off entirely. The exported mesh is delivered exactly as Gaussian Opacity Fields extracted it, and `metadata.json` records the cleanup as skipped. |

## Mesh cleanup (Phase 7)

After the mesh is extracted and copied to `geometry/high_quality_mesh.ply`,
and before anything downstream reads it, the orchestrator cleans that
mesh in place. This is duty 6 of the plan's Automation Layer: outlier
removal and small component filtering. It is the orchestrator's own
standard library code operating on the PLY file; no new tool is
installed or run.

Placement and what it does not touch, stated plainly:

- It changes only `geometry/high_quality_mesh.ply`. In a merged
  pipeline the order is: extraction, export, cleanup, then the
  mesh-to-GLB conversion, then collision, so the GLB is built from
  the cleaned mesh.
- It does NOT touch `visuals/scene.ply`. That file is the appearance
  layer (the trained splat), not geometry, and cleaning it would
  change what the scene looks like, not what it collides with. It is
  also the collision stage's input, so the collision stage's input
  is unchanged by cleanup; the collision mesh itself is built from
  the splat, exactly as in Phase 1.

The two rules:

1. **Outlier removal.** Pieces of the mesh are grouped into connected
   components: vertices joined by faces that share a vertex, with a
   vertex in no face counting as its own component. The largest
   component, by vertex count, is the main body. The cleanup works
   out the main body's centre point and how far its vertices sit
   from that centre, on average and with what spread (the standard
   deviation). A separate component is removed as an outlier when
   its centre is farther from the main body's centre than both the
   main body's radius (its farthest vertex) and the average distance
   plus `--cleanup-outlier-sigma` (default 5.0) times the spread. A
   single vertex of the main body itself is removed as a spike when
   its distance passes that same average plus five times the spread
   limit, and every face touching a removed vertex is removed with
   it. Five standard deviations is deliberately conservative: the
   corners of a real room sit well inside it, so they are kept,
   while stray geometry far from the room is removed.
2. **Small component filtering.** After outlier removal, the
   components are worked out again. A component other than the
   largest is dropped when its vertex count is below the larger of
   `--cleanup-min-component-vertices` (default 10) and
   `--cleanup-min-component-fraction` (default 0.01, one percent)
   times the largest component's vertex count. Ten vertices is the
   absolute floor because a fragment smaller than that carries no
   usable surface; the one percent fraction makes the floor grow
   with scene size instead of staying fixed. The largest component
   is always kept, even when it is itself small, so a tiny but clean
   mesh passes through with its counts unchanged.

Every run records the cleanup in `metadata.json` under the top-level
key `mesh_cleanup`, with: whether it was enabled, whether it was
skipped and why, the vertex and face counts before and after, how
many vertices and faces each rule removed, how many components
there were before and after and how many each rule dropped, and the
three thresholds under `thresholds`. A dry run records the cleanup
as skipped, because no mesh exists yet. Turning cleanup off with
`--no-cleanup` also records it as skipped.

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
| `metadata.json` | A record of the run | What was run, with which settings, and what it produced: input, parameters, stage timings, Gaussian count, and mesh triangle count where the tools report them. Check this first when comparing two runs. |

The split that matters: the mesh is the truth for geometry and collision,
the splat is the truth for appearance. The hybrid output keeps both, rather
than asking one format to do both jobs.

## What is NOT in Phase 1

- **No VCAR segmentation yet.** Nothing is split into per-object splats.
  The `segmentation/` output folder is reserved for this and stays empty.
  Segmentation is Phase 3.
- **No VRAM monitoring and no hierarchical chunking yet.** The orchestrator
  does not watch video memory and does not split a large scene into chunks
  for training. If a scene runs out of memory on the 16 GB card, raise
  `--resolution` and run again. Automatic chunked training is Phase 2.
- **No .glb conversion of the high-quality mesh yet.** The high-quality
  mesh is delivered as `high_quality_mesh.ply`, exactly as Gaussian
  Opacity Fields extracts it. Only the collision mesh is a `.glb` in
  Phase 1.
- **No manual mesh cleanup.** Automated cleanup is in (see the mesh
  cleanup section above); anything beyond those two rules, such as
  retopology or hole filling, still happens in Blender.
- **No Blender or Unreal automation.** The outputs are files ready to
  import. Importing them, and any manual cleanup, happens in Blender and
  Unreal as normal.
