# splat2world: Usage

Phase 1 pipeline plus Phase 2 part 1 (VRAM monitoring during training).

The Phase 1 orchestrator takes an iPhone video, or a folder of images, and
runs the whole pipeline in order: frame extraction (video only), COLMAP,
Gaussian Opacity Fields training, Gaussian Opacity Fields mesh extraction,
and splat-transform collision generation. One command, no manual steps
between stages. If any stage fails, or any required tool is missing, the
run stops and says so. It never substitutes another tool. While the
Gaussian Opacity Fields training stage runs, the orchestrator also polls
the graphics card memory in use with `nvidia-smi` (once per second by
default) and records the peak in `metadata.json` under `vram`. That
monitoring is instrumentation only: if `nvidia-smi` is absent or fails,
the run continues and `metadata.json` records that monitoring was
unavailable, with the reason.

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
| `--dry-run` | off | Print every stage command without running anything, and write the output layout plus a metadata file marked as a dry run. Does not check that tools are installed; a real run checks tools first and stops, naming any that are missing. A dry run does not monitor VRAM; its metadata records VRAM monitoring as unavailable because it was a dry run. |
| `--nvidia-smi-bin` | `nvidia-smi` | The `nvidia-smi` program to poll for video memory during Gaussian Opacity Fields training. Only used for monitoring. If it is not found, training still runs and the metadata records monitoring as unavailable. |
| `--vram-poll-interval` | `1.0` | Seconds between video memory polls during training. Must be greater than zero. Smaller values sample more often and add a little more overhead; larger values can miss a short peak. |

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
| `metadata.json` | A record of the run | What was run, with which settings, and what it produced: input, parameters, stage timings, and a `vram` entry for the training stage (`peak_mib` in mebibytes, `samples`, `available`, and `unavailable_reason` when monitoring could not run). Check this first when comparing two runs. |

The split that matters: the mesh is the truth for geometry and collision,
the splat is the truth for appearance. The hybrid output keeps both, rather
than asking one format to do both jobs.

## What is NOT in Phase 1

- **No VCAR segmentation yet.** Nothing is split into per-object splats.
  The `segmentation/` output folder is reserved for this and stays empty.
  Segmentation is Phase 3.
- **VRAM monitoring is in; hierarchical chunking is not.** Since Phase 2
  part 1, the orchestrator watches video memory during Gaussian Opacity
  Fields training and records the peak in `metadata.json`. It does not
  act on that peak and does not split a large scene into chunks for
  training. If a scene runs out of memory on the 16 GB card, raise
  `--resolution` and run again. Automatic chunked training is the other
  half of Phase 2 and is not built yet: it needs a design decision first,
  because switching trainers mid-run would conflict with this project's
  no-fallbacks rule for pipeline stages.
- **No .glb conversion of the high-quality mesh yet.** The high-quality
  mesh is delivered as `high_quality_mesh.ply`, exactly as Gaussian
  Opacity Fields extracts it. Only the collision mesh is a `.glb` in
  Phase 1.
- **No Blender or Unreal automation.** The outputs are files ready to
  import. Importing them, and any manual cleanup, happens in Blender and
  Unreal as normal.
