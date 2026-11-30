# splat2world Setup (Phase 1 pipeline, Phase 4 quality checks)

How to prepare a machine to run the orchestrator. The orchestrator is a
single Python file, standard library only. Everything else in this pipeline is
an external tool, and the orchestrator checks for each one before it starts.
If a tool is missing, the run stops with an error naming the tool. It never
substitutes a different tool.

Phase 4 adds no new tool and nothing to install. The quality checks run
inside `orchestrator.py` itself, using only the Python standard library,
and read the output files the pipeline already produces (the COLMAP sparse
model, the two PLY files, and the collision GLB) plus `metadata.json`.

## Prerequisites

- NVIDIA RTX 4060 Ti 16 GB graphics card. The pipeline is built and tuned
  around that 16 GB video memory limit.
- A current NVIDIA driver and CUDA, working on Windows or Linux. Gaussian
  Opacity Fields training runs on the graphics card, so a working CUDA
  install is not optional.
- 32 GB of system memory recommended.
- Python 3, to run `orchestrator.py`. The orchestrator itself uses only the
  Python standard library, so there is nothing to install for it.
- An iPhone 15 Pro Max video (or a folder of still images) of the scene, with
  good overlap between frames and controlled lighting where possible.

## 1. COLMAP

What it does here: structure from motion. It works out where the camera was
for every frame and builds the sparse point cloud and camera poses that
Gaussian Opacity Fields trains from.

Install: the standard COLMAP install for your operating system, from the
COLMAP site or your package manager. The command line program must be on
your path under the name `colmap`.

Verify:

```
colmap -h
```

This should print the COLMAP help text with its list of commands, including
`feature_extractor`, `sequential_matcher`, `exhaustive_matcher`, and `mapper`.

## 2. ffmpeg

What it does here: video frame extraction only. When the input is a video
file, ffmpeg pulls still frames out of it at the rate set by `--fps`, and
COLMAP works on those frames. When the input is a folder of images, ffmpeg
is not used, and the orchestrator does not check for it on an image-folder
run. It is checked at the start of every video run, before any stage runs.

Install: the standard ffmpeg install for your operating system, from the
ffmpeg site or your package manager. The program must be on your path under
the name `ffmpeg`.

Verify:

```
ffmpeg -version
```

This should print the ffmpeg version and build information as the first line.

## 3. Gaussian Opacity Fields (GOF)

What it does here: training and mesh extraction. GOF trains the Gaussian
splat from the COLMAP scene, with geometry regularization, and then extracts
the high-quality mesh directly from the trained model. This mesh is the
geometry source of truth for the whole pipeline.

Repository: https://github.com/autonomousvision/gaussian-opacity-fields

Install summary, following the GOF repository's own instructions:

1. Clone the repository to a location you will keep. The orchestrator needs
   that path later, passed in as `--gof-dir`.
2. Create the environment the GOF README specifies. Its pinned stack is a
   conda environment with Python 3.8 and PyTorch 1.12.1 with CUDA 11.3
   (`torch==1.12.1+cu113`). Use their pinned versions, not newer ones, for
   Phase 1.
3. Install the rest of the GOF requirements as their README describes,
   including its submodules.

The two commands the orchestrator runs inside that clone are:

```
python train.py -s <scene> -m <model>
python extract_mesh.py -m <model> --iteration 30000
```

After mesh extraction, the mesh is at
`<model>/test/ours_30000/fusion/mesh_binary_search_7.ply` (the `30000` is the
training iteration count).

Verify the clone is complete by checking both entry points exist:

```
ls <path-to-GOF-clone>/train.py <path-to-GOF-clone>/extract_mesh.py
```

Both files should be listed. If one is missing, the clone is incomplete and
the orchestrator will stop rather than run a partial pipeline.

## 4. splat-transform

What it does here: collision. It takes the trained splat, voxelizes it,
seals the outside, carves out the space a person can walk through from the
seed position, and writes the collision mesh.

Install: splat-transform is a PlayCanvas tool distributed through npm:

```
npm install -g @playcanvas/splat-transform
```

This requires Node.js and npm to be installed first, through their standard
installs. The program must be on your path under the name
`splat-transform`.

Verify:

```
splat-transform --help
```

This should print the splat-transform usage and its options.

A collision run produces three files together: a `.voxel.json` and
`.voxel.bin` pair (the voxel data) plus a `.collision.glb` next to them (the
collision mesh). The orchestrator renames and places these into the output
folder described in USAGE.md.

## Final check

With all four tools in place, first run the orchestrator in dry-run mode.
It prints the full command for every stage and runs nothing, so you can
check the paths and settings:

```
python orchestrator.py --input <video-or-image-folder> --output-dir <dir> --gof-dir <path-to-GOF-clone> --dry-run
```

A dry run does not check that the tools are installed. The tool check
happens at the start of a real run: if any tool above is missing, the real
run stops immediately and names it, before any stage runs. So the machine
is proven ready when a real run gets past that opening check and starts
its first stage.

A dry run also does not run the Phase 4 quality checks: its
`metadata.json` records them under `quality_checks` as skipped, with the
reason, because a dry run produces no outputs to check. A real run runs
the checks at the end, writes their full results into `metadata.json`
under `quality_checks`, and fails with an error naming every failed check
if any check fails. No extra setup, tool, or threshold file is needed for
this; the thresholds are named settings in `orchestrator.py` and can be
changed with the `--quality-...` command line options listed in USAGE.md.

The segmentation quality check needs nothing installed either. It runs
only on a run where segmentation was enabled (the Phase 3 stage, on its
own branch); it reads the VCAR prompt configuration file the run used
and the files in the output `segmentation/` folder. On a run without
segmentation it records itself as skipped, and an empty `segmentation/`
folder is not a failure.

The mesh GLB quality check also needs nothing installed. It reads the
header and JSON chunk of `geometry/high_quality_mesh.glb`, the primary
mesh written by the Phase 6 conversion stage (on its own branch), and
cross-checks its counts against the retained PLY. The conversion stage
is not part of this branch, so on a Phase 4 only run this check fails
by design; it is written for the merged pipeline, where the stage
always runs.

The mesh cleanup cross-check needs nothing installed either. It compares
the exported mesh's counts against the Phase 7 cleanup stage's own
record, when the merged pipeline hands that record to the quality
checks. This branch has no cleanup stage, so here the cross-check
records itself as not run and changes nothing.

## Troubleshooting

| Problem | What it means | What to do |
| --- | --- | --- |
| Orchestrator stops with a "tool not found" error naming `colmap`, `ffmpeg`, or `splat-transform` | That program is not installed, or it is installed but not on your path | Install it as described above, confirm its verify command works in the same terminal, then run again |
| Orchestrator stops because `train.py` or `extract_mesh.py` is missing | The path passed as `--gof-dir` is wrong, or the GOF clone is incomplete | Check the path points at the root of the GOF clone, and re-clone or complete the clone if a file is missing |
| CUDA out of memory during GOF training on the 16 GB card | The scene at the current image resolution does not fit in 16 GB of video memory | Run again with a higher `--resolution` value, for example `--resolution 4` instead of the default `2`. A higher value trains on smaller images, which uses less video memory. This is a parameter change, not a tool change. Reducing `--iterations` also shortens the run but does not fix the memory peak the same way |
| COLMAP finds too few camera poses | The frames do not overlap enough, or the video moved too fast or blurred | Re-capture with slower movement and more overlap. For a folder of separate photos, `--matcher exhaustive` can match more image pairs than the default sequential matcher |
| The collision mesh has holes or blocks a walkable area | The seed position or voxel size does not fit the scene | Check `--seed-pos` is a point inside the walkable space (default is `0,1.6,0`, eye height at the origin), and try a smaller `--voxel-size` for finer detail |
| Run fails at the end with a "quality checks failed" error | One or more Phase 4 checks failed on the real outputs; `metadata.json` was still written, with the failed checks recorded under `quality_checks` | Open `metadata.json`, find the entries in `quality_checks.checks` with `passed: false`, and read their `detail`, `measured`, and `thresholds`. A low registered fraction points at capture overlap; a low vertex, face, or Gaussian count points at training or mesh extraction; a bad collision GLB points at the splat-transform stage. Fix that stage and run again; do not lower a threshold just to make a bad run pass |
