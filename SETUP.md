# splat2world: Setup

How to prepare a machine to run the orchestrator
(Phase 1 pipeline plus Phase 2 part 1 VRAM monitoring, Phase 3 VCAR segmentation, and Phase 4 quality checks). The orchestrator is a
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
- A current NVIDIA driver and CUDA, working on Windows or Linux. FasterGS
  training runs on the graphics card, so a working CUDA install is not
  optional.
- 32 GB of system memory recommended.
- Python 3, to run `orchestrator.py`. The orchestrator itself uses only the
  Python standard library, so there is nothing to install for it.
- An iPhone 15 Pro Max video (or a folder of still images) of the scene, with
  good overlap between frames and controlled lighting where possible.

## 1. COLMAP

What it does here: structure from motion. It works out where the camera was
for every frame and builds the sparse point cloud and camera poses that
the trainer works from. The orchestrator also runs COLMAP's
`image_undistorter` after the mapper: the undistorted images and PINHOLE
cameras it writes are what the FasterGS trainer consumes, and what the
TSDF mesh stage reads its cameras from.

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

## 3. FasterGS in the NeRFICG framework (training)

What it does here: training. FasterGS is a method plugin for the NeRFICG
framework; it trains the Gaussian splat from the undistorted COLMAP
scene. It replaced the previous trainer because it trains the same
30,000 iterations in minutes instead of hours on the 16 GB card (the
live run on the target machine: about 21 minutes for the full run, whole
card peak about 6 GB).

Repositories: the NeRFICG framework (https://github.com/nerficg-project/NeRFICG)
with FasterGS placed inside it as a method plugin, at
`src/Methods/FasterGS` in the framework clone.

Install summary, following the framework's own instructions:

1. Clone the NeRFICG framework to a location you will keep, and place
   FasterGS at `src/Methods/FasterGS` inside it, as the framework's
   method layout expects. The orchestrator needs the framework path
   later, passed in as `--nerficg-dir`.
2. Create the framework's environment and build its CUDA backend with
   its own install script, as its README describes. The live run used
   Python 3.11 with PyTorch 2.8.0 and CUDA toolkit 12.8, built for the
   target card.
3. The Python that runs the orchestrator's subprocesses (`--python-bin`)
   must be the framework environment's Python: it runs both the
   framework's `train.py` and the TSDF stage script in section 4.

How the orchestrator drives it: before the training stage, the
orchestrator writes a config file (`fastergs_config.yaml` in the work
folder) recording the settings the live run used: the framework's
Colmap dataset on the undistorted scene, `IMAGE_SCALE_FACTOR 0.5`
(half-scale training images), `APPLY_PCA false` (the splat stays in the
COLMAP coordinate frame the mesh stage needs), the iteration count, and
checkpoint saving on (final checkpoint plus training state, so a long
run is resumable). It then runs, inside the framework clone:

```
python train.py --config <work-dir>/fastergs_config.yaml
```

After training, the exported splat is at `<model>/final.ply`, and the
checkpoints are in the run's checkpoints folder.

Verify the clone is complete by checking the entry point and the method
plugin exist:

```
ls <path-to-NeRFICG-clone>/train.py <path-to-NeRFICG-clone>/src/Methods/FasterGS
```

If either is missing, the clone is incomplete and the orchestrator will
stop rather than run a partial pipeline.

## 3.5 DVLT (the default pose source)

What it does here: the camera poses. DVLT (NVIDIA's feed-forward
reconstruction model) predicts every frame's pose and intrinsics in
one pass; the pipeline then refines those poses with the Keystone-form
recipe (feature matching, triangulation, and five rounds of
re-triangulation plus bundle adjustment, all driven by `dvlt_pose.py`
beside the orchestrator, using the COLMAP install from section 1). The
refined model is what the undistortion stage consumes, exactly as a
COLMAP mapper model is consumed on the `--pose-source colmap` path.
Only runs with the default `--pose-source dvlt-refined` need this
section; `--pose-source colmap` runs skip DVLT entirely.

Install summary:

1. Clone the DVLT repository (https://github.com/nv-tlabs/dvlt) to a
   location you will keep, and create its environment with the
   repository's own instructions (Python 3.12, PyTorch 2.5.1). Pass
   the environment's Python as `--dvlt-python-bin` and the checkout as
   `--dvlt-src`. No patch to the checkout is needed: the decode
   chunking the pipeline relies on is passed to the model as a
   constructor setting (`--dvlt-decode-chunk-size`, default 16).
2. Download the weights from the `nvidia/dvlt` Hugging Face repository
   (`model.safetensors` and `config.json`) into a folder and pass that
   folder as `--dvlt-weights`. The model's DINOv2 backbone downloads
   automatically on first use, as in the repository's own demo.

Verify the install in the DVLT environment's Python:

```
python -c "import torch, accelerate, dvlt; print(torch.__version__)"
```

This should print the torch version without an import error. The
orchestrator also checks these three imports in the configured DVLT
Python before any stage runs, so a missing one fails the run in
seconds rather than after frame extraction.

## 4. TSDF mesh stage (gsplat, Open3D, pycolmap, torch, plyfile)

What it does here: the mesh. Depths are rendered from the trained splat
itself with gsplat (its rasterizer returns expected depth and
accumulated opacity per pixel; the framework's own renderer returns
only colour, which is why the depths do not come from it), pixels with
accumulated opacity below 0.5 are masked out as unreliable, and the
depths are fused with Open3D's scalable TSDF volume into the
high-quality mesh. The stage script is `tsdf_mesh.py` in this
repository; it writes `<model>/tsdf/mesh.ply`, which the orchestrator
exports as `geometry/high_quality_mesh.ply`. Voxel length and
truncation are derived from the measured scene extent (extent / 512,
truncation 4x) unless `--tsdf-voxel-length` pins them, and the values
used are recorded in a JSON file beside the mesh.

Install: gsplat, Open3D, pycolmap, torch and plyfile go into the same
framework environment as section 3 (the live run's environment), with
the package manager that environment uses. Verify by importing all
five in that environment's Python:

```
python -c "import gsplat, open3d, pycolmap, torch, plyfile; print(gsplat.__version__, open3d.__version__)"
```

This should print the two version strings without an import error.
The orchestrator also checks these five imports in the configured
Python before any stage runs, so a missing one fails the run in
seconds rather than after training.

## 5. splat-transform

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

## 6. nvidia-smi (VRAM monitoring only, not a required tool)

What it does here: video memory monitoring only. While FasterGS
training runs, the orchestrator polls `nvidia-smi` for the graphics
card memory in use and records the peak in `metadata.json` under `vram`.

`nvidia-smi` normally ships with the NVIDIA driver, so on a machine with a
working driver install there is usually nothing extra to install. The
orchestrator does not check for it in its opening tool check and a real
run does not stop if it is missing: training still runs, and the metadata
records `vram.available` as `false` with an `unavailable_reason`. That is
an instrumentation gap, not a pipeline failure.

Verify, if you want monitoring on the target machine:

```
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
```

This should print one integer per graphics card: memory used, in
mebibytes.

## 7. VCAR (only for segmentation runs, with `--segment`)

What it does here: segmentation. VCAR splits a trained Gaussian splat into
per-object Gaussian subsets, with no extra training. It is only checked and
only run when a run passes `--segment`; a Phase 1 run without that flag
does not need VCAR at all.

Read this before installing: VCAR is not a one-command automatic
segmenter, and this setup follows its real interface, checked against its
repository (https://github.com/DDKK0526/VCAR) on 2026-11-29.

- Every object needs a prompt: a text prompt, or foreground and background
  points, or a box, on a chosen training view. Nothing in VCAR finds all
  objects in a scene on its own.
- Its graphical programs (`seg_iter_gradio.py` for training views and
  `seg_interactive_viewer.py` for free viewpoints) are driven by a person
  in a browser. They cannot be automated by this orchestrator.
- Its only non-interactive program is a benchmark reproduction runner,
  `eval_utils/run_lerf_ovs.py`. That is the program the orchestrator
  drives. It needs a prompt configuration file and a data root in VCAR's
  own layouts (below), including ground-truth masks, because the runner
  also evaluates each result against those masks.
- VCAR talks to a separate SAM3 service while it runs. The service is
  started by hand (below) and must stay running for the whole
  segmentation stage.

Install summary, following VCAR's own `Install.md`:

1. Clone the repository to a location you will keep. The orchestrator
   needs that path later, passed in as `--vcar-dir`.
2. Create its environment. VCAR's reference environment is Linux with
   Python 3.12, CUDA toolkit 11.8, and PyTorch 2.7.0 with CUDA 11.8.
   Note this is a different, newer stack than the FasterGS framework
   environment in section 3; plan for two environments.
3. Clone SAM3 and the upstream Gaussian Splatting repository into the
   VCAR root, under the folder names `sam3` and `gaussiansplatting`, at
   the revisions VCAR's `Install.md` pins, and install them and
   `requirements.txt` in the order that file describes.
4. Download the SAM3 weights file `sam3.pt` into `sam3/weights/` inside
   the VCAR clone, following VCAR's `Install.md` (the weights are fetched
   from the SAM3 model page it links, after signing in there).

Verify the clone is complete by checking both entry points the batch
path uses exist:

```
ls <path-to-VCAR-clone>/eval_utils/run_lerf_ovs.py <path-to-VCAR-clone>/sam3_segment_api.py
```

Both files should be listed. If one is missing, the clone is incomplete
and a segmentation run will stop rather than run a partial pipeline.

Before a segmentation run, start the SAM3 service from the VCAR root, in
the VCAR environment, and leave it running:

```
python sam3_segment_api.py
```

It listens on `http://localhost:8000` by default. If it listens somewhere
else, pass that address with `--vcar-api-url`.

A segmentation run also needs two inputs prepared in VCAR's own formats:

- A prompt configuration file (`--vcar-config`): a comma-separated file
  with one row per object. Each row names `scene_name` and `object_name`
  and carries exactly one kind of prompt: `prompt_text`, or `fg_points`
  and `bg_points`, or a `box`, plus `first_frame_idx` for the training
  view the prompt applies to. VCAR's `configs/lerf_ovs/README.md`
  documents every column and its defaults.
- A data root (`--vcar-data-root`): one folder per `scene_name` in the
  configuration, each holding `model/` (the trained model, with
  `cfg_args` and `point_cloud/iteration_30000/point_cloud.ply`),
  `images/`, `sparse/0/`, and `masks/` (ground-truth masks named
  `<object>_frame_<number>_mask.jpg`, which the runner evaluates
  against).

Not yet proven: whether a model trained by FasterGS loads in VCAR's
runner unchanged. Both are built on the same Gaussian Splatting data
format, but no run on the target graphics card machine has tested this
yet. Treat the first real segmentation run as that test.
## Mesh cleanup (Phase 7)

The automated mesh cleanup stage (outlier removal and small
component filtering, duty 6 of the plan's Automation Layer) is part
of `orchestrator.py` itself. It reads and rewrites the extracted
PLY mesh with its own PLY reader and writer, so there is no extra
external tool for it. Its settings are the three `--cleanup-...`
options and `--no-cleanup`, described in USAGE.md.

For speed on large meshes the cleanup has an optional fast path
that needs two Python packages:

```
pip install numpy scipy
```

Why: on a 20.3 million vertex mesh the pure-Python connected
components and filtering loops take hours. The fast path labels
connected components with scipy's compiled
`sparse.csgraph.connected_components`, splitting the face edges
across one worker process per core, and does the centroid,
distance and filtering work in numpy. Results are identical to
the pure-Python implementation (same keep lists, same metadata,
same output bytes; this is pinned by tests in
`tests/test_orchestrator.py`). The NeRFICG framework environment
used to run the pipeline on the target machine includes numpy
and scipy already; and if it does not, the
fallback below applies automatically, so a missing package can
never break a run.

If numpy or scipy is not installed, the cleanup automatically
uses the pure-Python implementation, which is always present and
needs nothing installed; it is slower on very large meshes. The
progress prints state which path ran (`fast path: numpy/scipy`
or `fallback: pure python`). Setting the environment variable
`SPLAT2WORLD_CLEANUP_FAST=0` forces the pure-Python path.

## 8. Mesh to GLB conversion (no install)

What it does here: the plan's primary faithful mesh is a GLB file, but
the TSDF mesh stage produces a PLY file. After the export step, the
orchestrator converts that PLY to `geometry/high_quality_mesh.glb` itself,
in a stage named `mesh_to_glb`.

Install: nothing. The converter is part of `orchestrator.py` and uses only
the Python standard library, the same Python that is already required
above. There is no Assimp install and no Blender install for this stage.
Two external routes were evaluated and rejected for this project:

- Assimp (`assimp export mesh.ply mesh.glb`) would add a native program
  to install and keep current on the target machine, and its own README
  lists its glTF 2.0 exporter as partial.
- Blender in background mode (`blender -b --python ...`) would add a
  multi-gigabyte install whose PLY importer and glTF exporter run a full
  scene pipeline of their own, and headless Blender is a separate
  runtime that can fail independently of this pipeline.

The converter reads ASCII and binary PLY (the TSDF mesh is binary little
endian), preserves vertex and face counts exactly, keeps per-vertex
normals, colours, and texture coordinates when the PLY carries them,
computes normals from the faces when it does not, and writes a glTF 2.0
binary container (GLB). Its check runs at the start of every real run,
with the other tool checks: it verifies the standard library pieces it
is built from and stops, naming anything missing, before any stage runs.
If the exported PLY is missing when the stage runs, the stage stops and
names it.

Verify: no separate command. Run the unit tests from the repository
root; the conversion tests build a GLB from PLY fixtures and parse the
container back, checking the magic bytes, the JSON chunk, the declared
lengths, and that the counts survive:

```
python -m unittest discover -s tests
```

## Final check

With all four external tools in place (the GLB conversion needs no
tool), first run the orchestrator in dry-run mode.
It prints the full command for every stage and runs nothing, so you can
check the paths and settings:

```
python orchestrator.py --input <video-or-image-folder> --output-dir <dir> --nerficg-dir <path-to-NeRFICG-clone> --dry-run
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
only on a run where segmentation was enabled; it reads the VCAR prompt configuration file the run used
and the files in the output `segmentation/` folder. On a run without
segmentation it records itself as skipped, and an empty `segmentation/`
folder is not a failure.

The mesh GLB quality check also needs nothing installed. It reads the
header and JSON chunk of `geometry/high_quality_mesh.glb`, the primary
mesh written by the conversion stage, and
cross-checks its counts against the retained PLY.

The mesh cleanup cross-check needs nothing installed either. It compares
the exported mesh's counts against the cleanup stage's own
record, which the pipeline hands to the quality
checks.

## 9. Segment Anything (only for InstanceRecon runs, with `--instance-recon`)

What it does here: predicted instance masks. The InstanceRecon stage
(`instance_recon.py`, beside the orchestrator) runs Segment Anything's
automatic mask generator on the posed undistorted images; everything
after the masks (lifting, association, graph coloring, per-volume
TSDF fusion, component extraction) uses the same Python environment
as the TSDF stage (section 4), plus scipy, which that environment
already carries on the target machine.

Install the package into the pipeline Python environment:

```
pip install segment-anything
```

Download the checkpoint that matches `--sam-model-type` (the default
is `vit_h`) from Meta's official release page,
https://github.com/facebookresearch/segment-anything#model-checkpoints
(for `vit_h`: `sam_vit_h_4b8939.pth`, about 2.6 GB), and pass its path
with `--sam-checkpoint`. Segment Anything is Apache-2.0. The
orchestrator checks the checkpoint file exists before any stage runs
and stops, naming it, if it does not.

There is no InstanceRecon authors' code to install: the paper
(Schmid and others, 2026-11-27) has released no code and no weights
(checked 2026-11-30), so the stage implements the paper's
decomposition method itself, as its own module docstring records.

## 10. TRELLIS.2 (only for completion runs, with `--complete-objects`)

What it does here: per-object completion, step two of InstanceRecon. For each eligible instance, TRELLIS.2 generates a complete object from one observed view's image crop; the stage script (`trellis2_completion.py`, beside the orchestrator) aligns the generated mesh to the measured mesh and verifies the agreement. TRELLIS.2 is Microsoft's model: code at github.com/microsoft/TRELLIS.2, weights at huggingface.co/microsoft/TRELLIS.2-4B, both MIT (the pipeline also loads Meta's DINOv3 image encoder under its own licence). Paper: arXiv:2512.14692.

TRELLIS.2 runs in its OWN environment, not the pipeline environment: its setup compiles custom CUDA packages (flash-attention, nvdiffrast, nvdiffrec, cumesh, o-voxel, flexgemm) against a CUDA toolkit (12.4 recommended) with PyTorch 2.6.0. Follow the repository's own installation section: clone the repository with `--recursive`, then run its `setup.sh` with the flags its README names, inside a fresh conda environment. Add Open3D and pycolmap to that environment afterwards (the completion script uses them for alignment, verification, and camera loading):

```
pip install open3d pycolmap
```

Point the orchestrator at the checkout with `--trellis2-repo` and at the environment's interpreter with `--completion-python-bin`. The weights download from Hugging Face on first pipeline load (or pre-download the `microsoft/TRELLIS.2-4B` snapshot and pass its path with `--trellis2-model`).

Hardware, plainly: Microsoft states a graphics card with at least 24 GB of memory is necessary and has verified only A100 and H100 cards. On a 16 GB card the 512 resolution tier (`--completion-pipeline-tier 512`, the default) is the only tier expected to fit; prove it on one object (`--completion-max-objects 1`) before a full batch.

Verified on a 16 GB card (RTX 4060 Ti, 2026-12-01, full 46-object village batch at the 512 tier, 45 completed): the vendor setup script installs unpinned dependencies, and three adjustments were needed in the TRELLIS.2 environment. Pin `transformers` to 4.57.x (with 5.x the vendor DINOv3 feature extractor fails, because the model's layer layout changed). Install `xformers` and run with the environment variable `SPARSE_ATTN_BACKEND` set to `xformers`: the sparse-attention default is flash-attention, its build is the fragile one, and the sparse config does not accept the `sdpa` backend that the dense attention accepts through `ATTN_BACKEND`. CuMesh needs newer CUDA headers than a 12.1 toolkit ships (the CUDA 12.8 CCCL headers overlaid on the local toolkit worked), and nvdiffrec needs the toolkit's stub `libcuda` directory on the library path. Full run record: `proof/trellis2-completion-results.md`.

## Troubleshooting

| Problem | What it means | What to do |
| --- | --- | --- |
| Orchestrator stops with a "tool not found" error naming `colmap`, `ffmpeg`, or `splat-transform` | That program is not installed, or it is installed but not on your path | Install it as described above, confirm its verify command works in the same terminal, then run again |
| Orchestrator stops because `train.py` or the FasterGS method plugin is missing | The path passed as `--nerficg-dir` is wrong, or the framework clone is incomplete | Check the path points at the root of the NeRFICG clone, that FasterGS sits at `src/Methods/FasterGS` inside it, and re-clone or complete the clone if a file is missing |
| A segmentation run stops because a VCAR file, the configuration file, or the data root is missing | The path passed as `--vcar-dir` is wrong, the VCAR clone is incomplete, or the `--vcar-config` / `--vcar-data-root` inputs were not prepared | Check the paths, complete the clone, and prepare the configuration and data root in VCAR's formats as section 7 describes |
| A segmentation run stops with a segmentation error naming `--segment` and a missing option | `--segment` was passed without all three VCAR inputs | Add `--vcar-dir`, `--vcar-config`, and `--vcar-data-root`; all three are required for a segmentation run |
| The VCAR stage fails while the other stages worked | The SAM3 service is usually not running, or the configuration rows or data root do not match VCAR's formats | Start `sam3_segment_api.py` from the VCAR root and leave it running, check `--vcar-api-url` matches where it listens, and check the configuration and data root against section 7 |
| CUDA out of memory during FasterGS training on the 16 GB card | The scene at the current image scale does not fit in 16 GB of video memory | Run again with a smaller `--image-scale-factor` value, for example `0.25` instead of the default `0.5`. A smaller value trains on smaller images, which uses less video memory. This is a parameter change, not a tool change. Reducing `--iterations` also shortens the run but does not fix the memory peak the same way |
| `metadata.json` shows `vram.available` as `false` | `nvidia-smi` was not found, failed, or reported no values during training; training itself was not affected | If you need the peak, confirm the verify command in section 5 works in the same terminal, or pass the correct program with `--nvidia-smi-bin`, then run again |
| COLMAP finds too few camera poses | The frames do not overlap enough, or the video moved too fast or blurred | Re-capture with slower movement and more overlap. For a folder of separate photos, `--matcher exhaustive` can match more image pairs than the default sequential matcher |
| The delivered mesh is missing pieces that were in the raw extraction, or stray fragments are still present | The mesh cleanup thresholds do not fit the scene | Check the `mesh_cleanup` key in `metadata.json` first: it records exactly what each rule removed and the thresholds used. Raise `--cleanup-outlier-sigma` or lower the component floors to keep more, tighten them to remove more, or use `--no-cleanup` to deliver the mesh exactly as extracted |
| The collision mesh has holes or blocks a walkable area | The seed position or voxel size does not fit the scene | Check `--seed-pos` is a point inside the walkable space (default is `0,1.6,0`, eye height at the origin), and try a smaller `--voxel-size` for finer detail |
| Run fails at the end with a "quality checks failed" error | One or more Phase 4 checks failed on the real outputs; `metadata.json` was still written, with the failed checks recorded under `quality_checks` | Open `metadata.json`, find the entries in `quality_checks.checks` with `passed: false`, and read their `detail`, `measured`, and `thresholds`. A low registered fraction points at capture overlap; a low vertex, face, or Gaussian count points at training or mesh extraction; a bad collision GLB points at the splat-transform stage. Fix that stage and run again; do not lower a threshold just to make a bad run pass |
