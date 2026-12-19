> **Superseded record, kept as history (2026-11-30).** This design
> document was written when the pipeline's trainer and mesh stage were
> Gaussian Opacity Fields. That tool has since been removed from the
> pipeline entirely on the maintainer's order: training is now FasterGS in the
> NeRFICG framework, and the mesh comes from TSDF depth fusion. The
> comparison below is retained unchanged as the historical record of
> the Hierarchical 3D Gaussians design question; it does not describe
> the current pipeline. See SETUP.md and USAGE.md for the current one.

# Phase 2b Design Proposal: Hierarchical 3D Gaussians for Large Scenes

**Project:** splat2world
**Branch:** phase2b-design (off phase1-orchestrator, commit d76f5ed)
**Date:** 2026-11-29
**Status:** Design only. No pipeline code in this proposal.
**Question for the maintainer:** How, if at all, should Hierarchical 3D Gaussians enter a pipeline whose standing rule is no fallbacks?

This document answers four things:

1. What Hierarchical 3D Gaussians actually is, from its own paper and its own code repository.
2. Whether it can feed the existing Gaussian Opacity Fields mesh extraction and the splat-transform collision stage, or whether it replaces them.
3. Three separated options for the maintainer to rule on, with a recommendation.
4. What Phase 1 measurements would tell us a scene needs it, and the open questions only the maintainer can answer.

Plain English throughout. Every technical term is spelled out the first time it appears.

---

## 1. The conflict this proposal has to resolve

the maintainer's engineering plan version 2.1 says, in four places, that chunked training happens automatically:

- Executive summary: "falling back to chunked training only when the 16 GB VRAM budget is exceeded."
- Technology stack table: Hierarchical 3D Gaussians listed as "VRAM fallback."
- Stage 4, Large Scene Handling: "The orchestrator should automatically detect and switch to this path." Trigger: "Training or densification approaches 16 GB VRAM limit."
- Automation layer and VRAM Budget Strategy: "Monitor VRAM usage and automatically fall back to Hierarchical chunking if needed" and "Automatic fallback to Hierarchical 3D Gaussians chunk training."

VRAM means video memory, the memory on the graphics card itself. The target card, an NVIDIA RTX 4060 Ti, has 16 gigabytes of it.

the maintainer's standing rule for code is the opposite: no fallbacks. If the planned route fails, the code must fail, never silently substitute another tool or process.

Those two cannot both be built. An automatic switch from Gaussian Opacity Fields training to Hierarchical 3D Gaussians training is exactly a silent substitution of one training tool for another, with different inputs, different outputs, and, as Section 3 shows, a different and weaker geometry story. Phase 1 was built correctly under the standing rule: `orchestrator.py` on branch phase1-orchestrator has no memory monitoring, no chunking, and no second training path. Its own usage notes say that if a scene runs out of memory on the 16 gigabyte card, the user raises the `--resolution` downsampling value and runs again. Automatic chunked training is named there as Phase 2 work, not present.

So Phase 2b is not "add the automatic fallback." Phase 2b is the maintainer ruling on which of the options in Section 5 replaces the plan's automatic fallback language. Until he rules, no code should be written for this half of Phase 2.

---

## 2. What Phase 1 actually looks like today, so the proposal fits it

Read from `orchestrator.py` at commit d76f5ed on branch phase1-orchestrator (544 lines, one file, standard library only):

- One configuration object, `Config`, built from command line arguments in `_parse_args`. Existing flags include `--input-path`, `--output-dir`, `--work-dir`, `--gof-dir`, `--iterations` (default 30,000), `--resolution` (default 2, meaning images are downsampled by a factor of 2 for training), `--fps`, `--seed-pos`, `--voxel-size`, `--collision-mesh`, `--matcher`, and `--dry-run`. There is no mode flag today. Adding one flag fits the existing shape cleanly.
- Pure command builders with no side effects: `build_colmap_commands`, `build_gof_commands`, `build_collision_command`. A Hierarchical 3D Gaussians path would be a new builder, not an edit inside the Gaussian Opacity Fields builder.
- Stages are planned as a list in `_planned_stages`, then run in order by `_run`, which raises a `RuntimeError` naming the stage, the exit code, and the exact command when any tool fails. Failure is already loud and specific. That is the behavior the no fallbacks rule wants.
- The Gaussian Opacity Fields stage is two commands run inside the Gaussian Opacity Fields checkout: `train.py -s <scene> -m <model> -r <resolution> --iterations <n>`, then `extract_mesh.py -m <model> --iteration <n>`.
- Export expects exactly two files and fails if either is missing: the trained splat at `point_cloud/iteration_<n>/point_cloud.ply`, copied to `visuals/scene.ply`, and the extracted mesh `mesh_binary_search_7.ply`, copied to `geometry/high_quality_mesh.ply`.
- The collision stage runs splat-transform on the exported `visuals/scene.ply` and produces `geometry/scene.voxel.json` plus a collision mesh that is renamed to `geometry/collision_mesh.glb`.
- Metadata is written to `metadata.json` with input, parameters, stage timings, Gaussian count, and mesh triangle count where the tools report them. There is no video memory field in Phase 1 metadata yet. That is what the parallel Phase 2 video memory monitoring work adds.

Any large scene design has to respect that contract, or explicitly change it: one input, one planned list of stages, loud failure, two export files checked by name, one splat file feeding splat-transform.

---

## 3. What Hierarchical 3D Gaussians actually is

Short name used below: H3DGS. Full name: A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets. Authors: Bernhard Kerbl, Andreas Meuleman, Georgios Kopanas, Michael Wimmer, Alexandre Lanvin, and George Drettakis. Published in ACM Transactions on Graphics, volume 43, number 4, July 2024, presented at SIGGRAPH 2024. The same team lineage as the original 3D Gaussian Splatting paper.

Sources for everything in this section are listed in Section 8. The two primary sources are the paper itself and the official authors' code repository, `graphdeco-inria/hierarchical-3d-gaussians`. I read both directly. Statements I could not verify from those sources are marked as unverified.

### 3.1 The problem it was built for is much larger than splat2world's problem

H3DGS was built for street level captures covering hundreds of meters to several kilometers, with 5,800 to 28,000 images in the paper's own datasets, and up to tens of thousands of images and trajectories lasting up to one hour in its largest claims. Its comparison point is a scene so large that the original 3D Gaussian Splatting cannot train it or even render it at all on the authors' test system.

splat2world's stated target is a room to a building, captured on an iPhone 15 Pro Max, with frames extracted from video at 2 frames per second in Phase 1. A ten minute walk at that rate is 1,200 frames. That is below even the H3DGS toy example (1,500 images, 2 chunks) that the repository provides just to illustrate the steps.

This scale mismatch does not disqualify H3DGS. It does mean its costs, which are fixed costs paid before any chunk training starts, are being paid to solve a problem splat2world may never have. Section 5 prices that honestly for each option.

### 3.2 How it chunks and trains, step by step

From the repository's own running instructions, the method has two main stages, Reconstruction and a real-time viewer, and Reconstruction itself is a long chain:

**Preprocessing, before any Gaussian is trained:**

1. **Global calibration.** Run COLMAP, the camera calibration and sparse reconstruction tool, but with COLMAP's hierarchical mapper instead of the regular mapper Phase 1 uses, plus a custom image matcher, image rectification (undistorting the images), and an alignment and scaling step (`auto_reorient.py`) that makes the scene roughly metric so it can be cut into even cubes. The repository says this step took about 47 minutes on its toy example on an NVIDIA RTX A6000.
2. **Chunk generation.** Cut the global reconstruction into spatial chunks with `generate_chunks.py` / `make_chunk.py`. Chunks are cubes, 100 units on a side by default, with a padded global bounding box. Each chunk keeps between 100 and 2,000 cameras by default. Each chunk then gets its own two rounds of triangulation and bundle adjustment, which is a refinement of its camera positions and sparse points. The repository says this step took about 95 minutes on the toy example on an RTX A6000, and notes it can be skipped only if the global calibration is already accurate.
3. **Monocular depth maps.** Run a separate depth estimation model, Depth Anything V2 (recommended by the repository) or DPT (used in the paper), over every rectified image, then compute a `depth_params.json` per chunk that scales those relative depths to the scene. These depth maps are not optional decoration. They provide depth regularization during chunk training, which the method needs because large captures are sparse and contain textureless surfaces such as roads.

**Optimization, five steps, driven by `full_train.py`:**

4. **Scaffold.** Train one global, coarse 3D Gaussian Splatting scene over the whole area first, including a skybox. Every chunk trained later is anchored to this scaffold so the chunks agree with each other.
5. **Independent chunk training.** Train each chunk on its own with `train_single.py`, initialized from the scaffold, locked to the scaffold skybox, bounded to its cube, and regularized by the depth maps. Chunks can be trained in parallel, but the repository's parallel path is a SLURM cluster scheduler, which splat2world does not have. On one card, chunks train one after another.
6. **Hierarchy building per chunk.** Run a compiled C++ and CUDA program, `GaussianHierarchyCreator`, on each chunk's trained point cloud. This builds a tree: each leaf is one original Gaussian, and each interior node is one merged Gaussian that approximates all the Gaussians below it. Merging is weighted by opacity and projected size. This tree is the level of detail structure: distant content can be drawn with a few large merged Gaussians instead of millions of small ones.
7. **Hierarchy optimization per chunk.** Train again, with `train_post.py` for 15,000 iterations, optimizing only the interior merged nodes while the leaves stay frozen, sampling random target granularities so every level of the tree looks acceptable, always at full image resolution.
8. **Consolidation.** Run a second compiled program, `GaussianHierarchyMerger`, to merge all chunk hierarchies into one file, `merged.hier`, with a small cleanup that removes unnecessary nodes.

**Viewing:** The consolidated hierarchy is viewed in a dedicated real-time viewer built on SIBR, the authors' viewer framework, compiled separately from a second repository. The viewer streams the hierarchy to the graphics card, picks a cut through the tree for each view based on a granularity setting called tau, and holds a video memory budget for the scene representation (16,000 megabytes by default in the viewer, plus up to about 1.5 gigabytes more for framebuffers). It is not a Blender import and it is not an Unreal Engine import. Neither destination in the maintainer's plan reads a `.hier` file, based on everything in the plan and the repository. I found no exporter from `.hier` to a standard splat file in the repository's documented steps. That point is marked unverified in the narrow sense that I read the documented workflow end to end and no such export step appears in it.

### 3.3 Inputs and outputs, plainly

**Inputs H3DGS wants, which are not the inputs Phase 1 produces today:**

- Images sorted into a folder per camera, under a specific project layout, optionally with masks. Phase 1 produces one flat folder of frames from one video, from one moving camera. The per camera folder layout is a real difference for a single iPhone, not just a rename.
- A global COLMAP reconstruction made with the hierarchical mapper, rectified images, and a metric alignment step. Phase 1 produces a regular COLMAP reconstruction with the sequential or exhaustive matcher and no rectification or reorientation stage.
- Per image monocular depth maps and per chunk depth scale files, from a separate downloaded depth model. Phase 1 has no depth estimation stage at all.
- Its own compiled hierarchy creator and merger binaries (CMake, C++ and CUDA), its own Python environment (Python 3.12, PyTorch 2.3 in the repository instructions, versus Gaussian Opacity Fields' older environment in Phase 1), and optionally the separately compiled SIBR viewer.

**Outputs H3DGS produces:**

- Per chunk trained Gaussian point clouds, in the standard 3D Gaussian Splatting point cloud file format, one per chunk.
- Per chunk hierarchy files, then one consolidated `merged.hier` hierarchy file, plus the scaffold point cloud.
- Renders from its own hierarchy viewer or its `render_hierarchy.py` script.

**Outputs H3DGS does not produce:**

- No mesh. There is no mesh extraction step anywhere in its documented workflow. No marching tetrahedra, no marching cubes, no surface reconstruction of any kind.
- No per object segmentation.
- No single scene level splat file as its headline output. The headline output is the hierarchy, which is a different data structure from a flat list of Gaussians.

### 3.4 What it costs in time and complexity

Repository stated times, all on an NVIDIA RTX A6000, a 48 gigabyte professional card, for the toy example of 1,500 images in 2 chunks:

- Global calibration: about 47 minutes.
- Chunk generation, including per chunk bundle adjustment: about 95 minutes.
- Optimization (scaffold, chunk training, hierarchy building, hierarchy optimization, consolidation): about 171 minutes.
- Total: about 313 minutes, roughly 5.2 hours, before viewing.

Those are the authors' own numbers for their smallest example, on a card with three times splat2world's video memory. On an RTX 4060 Ti 16 GB, with chunks trained serially instead of in parallel, the same work should be expected to take longer, not less. I am not putting a specific multiplier on that, because I have no measured basis for one. The honest statement is: hours of preprocessing and training are the entry price, paid even when the scene turns out to have fit in the normal path.

Complexity cost, counted in things the maintainer's pipeline would have to own:

- A second full training system alongside Gaussian Opacity Fields, with its own environment, its own COLMAP variant, and its own preprocessing chain (5 preprocessing scripts before training, 5 optimization steps after).
- Two compiled native binaries that must be built and kept working (hierarchy creator and merger), plus a compiled viewer if anyone wants to look at the result the way the authors intend.
- A depth estimation model as a new dependency, with its own weights download.
- A chunk layout, a scaffold, and a consolidation step that have no counterpart in Phase 1 and cannot reuse Phase 1's command builders, path helpers, or export checks without new code for each.

### 3.5 The decisive question: does it feed the existing mesh and collision stages, or replace them?

**It replaces the training stage. It does not feed the mesh stage. It can only partly feed the collision stage, and only with new work that has never been tested.**

Reasoning, step by step:

1. **Gaussian Opacity Fields mesh extraction cannot be assumed to work on H3DGS output.** In Phase 1, `extract_mesh.py` is not a generic "turn any splat into a mesh" tool. It loads a model that Gaussian Opacity Fields itself trained, from that model's own folder and iteration, and extracts a mesh by finding the level set of the opacity field that Gaussian Opacity Fields' training specifically regularized to be surface like, then running marching tetrahedra over it. H3DGS Gaussians are trained by a different trainer, with different regularization (depth regularization and scaffold anchoring, not opacity field surface regularization). Nothing in the H3DGS paper or repository claims its Gaussians carry a usable opacity field level set, and nothing in the Gaussian Opacity Fields sources I checked claims it can extract a faithful mesh from another trainer's Gaussians. Treating "both produce a point cloud file" as "therefore mesh extraction transfers" would be exactly the kind of silent substitution the no fallbacks rule exists to prevent. Verdict: **do not design on the assumption that GOF mesh extraction works on H3DGS chunks. If the maintainer wants that claim, it needs its own small experiment first, with a pass or fail result, before any pipeline design rests on it.**

2. **The consolidated hierarchy cannot feed anything downstream at all.** splat-transform, VCAR segmentation, Blender, and Unreal all work on flat splat files or meshes. The consolidated output is a `.hier` tree file for the authors' own viewer. There is no documented conversion from `merged.hier` back to one flat scene level splat file in the repository workflow I read.

3. **Individual chunk point clouds are the only bridge, and it is a partial one.** Each chunk's trained point cloud is a standard 3D Gaussian Splatting file. splat-transform reads standard splat files (it reads the Phase 1 Gaussian Opacity Fields splat today), so feeding it one chunk's point cloud at a time is plausible. But that gives a collision mesh per chunk, not per scene, and stitching chunk collision meshes into one walkable scene level collision mesh is new, undesigned work with seam problems at every chunk boundary. VCAR segmentation in Phase 3 has the same per chunk versus per scene problem. And the visual splat delivered to Unreal would be N chunk files, not the single `visuals/scene.ply` the Phase 1 output contract promises.

4. **So an H3DGS run, as H3DGS actually exists, delivers a viewable hierarchy and per chunk splats. It does not deliver splat2world's headline output.** The plan's core philosophy is that the high quality mesh is the source of truth for geometry, collision, navigation, and gameplay, and the splat is only the appearance. H3DGS inverts that: it delivers appearance at massive scale and no geometry truth at all. Adopting it is therefore not "the same pipeline, bigger." It is a second pipeline whose output contract is weaker for the maintainer's stated purpose, unless and until a mesh route for chunked Gaussians is separately designed and proven.

That finding drives the options below. Any option that promises the full hybrid output (mesh plus splat plus collision) from an H3DGS run today would be promising something no source supports.

---

## 4. What Phase 1 measurements would tell us a scene needs it

The parallel Phase 2 video memory monitoring work is collecting peak video memory during Gaussian Opacity Fields training. This section says how to read that data. It proposes signals and thresholds for the maintainer to approve. It does not set them by itself, because the right threshold is a policy call tied to the option he picks in Section 5.

### 4.1 Signals that matter, in order

1. **Peak video memory during the densification part of training, not the average and not the final number.** Gaussian count grows during training as Gaussians split and clone. Memory peaks while the scene is still growing, typically well before the final iteration. A run that ends comfortably can still have peaked at the ceiling. The monitor should record the peak, the iteration at which it occurred, and the Gaussian count at that moment. All three belong in `metadata.json`.
2. **Gaussian count growth curve.** Peak memory at, say, iteration 7,500 and iteration 15,000, with the Gaussian count at each. If Gaussian count is still climbing steeply at the last checkpoint before an out of memory failure, the scene wants more Gaussians than the card can hold at that resolution. If the count had already flattened, the failure is more likely a transient spike that a resolution change can fix.
3. **Image count and training resolution together.** Memory scales with both the number of Gaussians and the size of the images being rendered each iteration. The same scene at `--resolution 2` and `--resolution 4` is two different memory problems. Every peak reading is meaningless without the resolution and the frame count recorded beside it.
4. **Whether the failure is in training, in mesh extraction, or in neither.** Marching tetrahedra mesh extraction has its own memory appetite, separate from training. A scene can train successfully and still run out of memory during extraction. The remedy for those two failures is different, and H3DGS only addresses the first one. In fact it makes the second one moot by having no mesh at all, which is a loss, not a remedy.
5. **System memory and disk during a hypothetical chunked run.** Chunking trades video memory for time, system memory, and disk: N chunk models, N hierarchies, depth maps for every image, and a scaffold, all on disk at once. Not a trigger signal, but a cost signal that should be recorded once, on the first large test, so the option the maintainer picks is priced with real numbers.

### 4.2 Proposed thresholds for the maintainer to approve

These are proposals, stated so he can accept, move, or reject each one. They assume the monitoring work reports peak video memory as a percentage of the card's 16,384 megabytes (16 gigabytes) actually usable, measured the same way every run.

- **Green, below 80 percent peak (below about 13.1 gigabytes).** Normal path is healthy. No action, no message beyond the number in metadata.
- **Amber, 80 to 92 percent peak (about 13.1 to 15.1 gigabytes).** The scene fit, but the next larger scene may not. This is the zone where the written guidance should appear in the run summary: the scene was close to the limit, and if a larger capture of the same space is planned, consider the choices in Section 5 before capturing, not after training fails. No automatic anything.
- **Red, above 92 percent peak, or any out of memory failure in training.** The normal path is at or past its limit for this scene at this resolution. Under every option in Section 5, the run's behavior in this zone is the thing the maintainer is ruling on. The measurement system's job is only to make the zone unmissable: peak percentage, iteration, Gaussian count, resolution, and frame count, printed in the error and in metadata, never buried in a log.
- **The "needs H3DGS" signal, if there ever is one, is a pattern, not a single spike.** Specifically: two or more real captures, at the coarsest resolution the maintainer is willing to accept for quality, that still peak in the red zone or fail out of memory in training, with Gaussian count still climbing at failure. One failure at fine resolution proves only that the resolution was too fine. Phase 1's own documented remedy, raising `--resolution` and running again, must be exhausted and recorded before "this scene needs chunking" is a supported claim about any scene.

### 4.3 What measurements cannot tell us

Peak video memory cannot tell us whether H3DGS output would be good enough for the maintainer's purpose, because the gap is not memory, it is the missing mesh (Section 3.5). A perfect trigger wired to a path that cannot deliver the hybrid output is a well instrumented dead end. That is why the trigger question and the option question must be decided together.

---

## 5. Options for the maintainer

Three options, fully separated. Each one states what it does, when it applies, what happens after, and what it costs. Option A and Option B are the two the task required. Option C is my own, and it is the one I recommend. The recommendation and its reasons are in Section 6, after all three are described, so each option can be read on its own terms first.

### Option A: H3DGS as an explicit mode chosen up front

**What it does.** The orchestrator gains one new command line flag, for example `--mode large-scene`, alongside the existing default mode. The mode is chosen by the person running the pipeline, before the run starts, and it is recorded in `metadata.json`. In large scene mode, the pipeline runs the H3DGS chain instead of the Gaussian Opacity Fields chain: H3DGS preprocessing (hierarchical mapper calibration, rectification, reorientation, chunk generation, depth maps), scaffold training, chunk training, hierarchy building, hierarchy optimization, and consolidation. The two modes never mix inside one run, and neither mode ever calls the other.

**When it applies.** When the user already knows, before running, that the capture is building scale or larger: a whole building, a long corridor system, a site walk that produced thousands of frames. In practice this knowledge comes from the amber and red measurements of earlier runs (Section 4), or from the capture itself (frame count and covered area).

**What happens after.** The run produces what H3DGS produces: per chunk splats and a consolidated hierarchy viewable in the authors' viewer. It does not produce `geometry/high_quality_mesh.ply`, because there is no proven mesh step for this mode (Section 3.5). The output contract for this mode must therefore be written differently and honestly: the run summary and metadata state that this mode delivers a viewable large scene and per chunk splats for collision experiments, and does not deliver the faithful mesh. If a mesh route for chunked Gaussians is later proven by its own experiment, this mode can adopt it then, as a new design, not as an assumption now. The normal mode is completely unchanged.

**What it costs.** The full H3DGS entry price from Section 3.4: a second training system to install, build, and maintain (two native binaries, a viewer, a depth model, a second Python environment, a different COLMAP workflow), hours of preprocessing and training per large scene on the 16 gigabyte card, and a permanent second output contract to document and support. It also costs a decision the maintainer has to make on every large capture, up front, with no safety net: pick the wrong mode for a scene that would have fit, and hours were spent for a weaker output. No fallbacks is respected in full. Nothing is ever substituted silently, because the human chose the route before anything ran.

### Option B: Stop on out of memory, with written instructions to re-run in H3DGS mode

**What it does.** There is only one pipeline, the Phase 1 pipeline, plus video memory monitoring. When training runs out of video memory, or when peak memory crosses the red threshold the maintainer approves in Section 4.2, the run stops. It does not retry, it does not downsample by itself, and it does not start any other tool. It prints and writes into metadata a specific error that names the stage, the peak memory, the iteration, the Gaussian count, the resolution, and the frame count, followed by written instructions: this scene exceeded the memory of the normal path at these settings, here is the exact command to run it in the large scene mode from Option A, and here is the exact command to run it in the normal path at a coarser resolution instead.

**When it applies.** To every run, always. It is not a mode. It is the failure behavior of the only mode there is, until and unless a large scene mode is built.

**What happens after.** A human reads the error and chooses: re-run coarser in the normal path and keep the full hybrid output, or re-run in large scene mode if that mode exists and accept its weaker output contract. Note the dependency honestly: Option B's instructions can only point at Option A's mode if Option A is also built. Built on its own, without Option A, Option B's instructions point only at the coarser resolution re-run, and the honest sentence in the error is that scenes above this size are not currently supported, with the measurements attached as the evidence for revisiting that later.

**What it costs.** Almost nothing to build: the monitoring from the parallel Phase 2 work, a threshold, and a well written error, all inside the existing `_run` failure shape. It costs the user one failed run per genuinely oversized scene, including the training time already spent when the failure happens late. That wasted run is the price of never guessing. It fully respects no fallbacks. Its weakness is that on its own it is a dead end for large scenes, not a route to them: it tells the user exactly what happened and exactly what to type next, but if no large scene mode exists, what to type next is "accept a coarser result or a smaller capture."

### Option C (recommended): Pre-flight sizing check, explicit mode, and a mesh experiment before any H3DGS commitment

**What it does.** Three parts, in this order, each gated on the previous one proving out:

1. **A pre-flight sizing check that runs before training and cannot change the route by itself.** After COLMAP finishes and before Gaussian Opacity Fields training starts, the orchestrator estimates the coming memory problem from things it already knows: frame count, image size at the chosen resolution, sparse point count, and the peak memory model fitted from the Phase 2 monitoring data on earlier real runs. If the estimate lands in the red zone, the run stops before training, not during it, with the same measurement rich error as Option B and the same two written re-run commands (coarser resolution now; large scene mode later, if built). If the estimate lands in green or amber, the run proceeds exactly as Phase 1 does today, and the estimate is recorded in metadata next to the measured peak so the estimator gets more honest with every run. The check is advisory in exactly one direction: it can stop a run early with information. It can never switch tools, change settings, or start anything.
2. **The explicit large scene mode from Option A, but built second, not first, and only if real captures prove the need.** The trigger for building it is the pattern in Section 4.2: at least two real captures that still fail or peak red at the coarsest acceptable resolution, with Gaussian count still climbing. Until that pattern exists on the maintainer's own captures, the mode is designed (this document) but not built, and no second training system is installed or maintained on speculation.
3. **Before the mode is built, one small standalone experiment answers the mesh question.** Take one already trained standard splat from a real Phase 1 run, or one H3DGS chunk trained from the authors' toy example, and test the two claims Section 3.5 flagged: whether Gaussian Opacity Fields mesh extraction produces a faithful mesh from Gaussians it did not train, and whether splat-transform produces a usable collision mesh from a single H3DGS chunk splat. Each claim gets a pass or fail with the output files kept as evidence. If both fail, the large scene mode, if built, is honestly a viewing only product and the maintainer decides whether that is worth having at all. If one passes, the mode's output contract can include exactly that piece and no more.

**When it applies.** Part 1 applies to every run from the day it is built. Part 2 applies only when the measurement pattern says real scenes need it. Part 3 applies once, before any commitment to Part 2.

**What happens after.** Most runs are untouched Phase 1 runs with a better early warning. Oversized scenes fail in minutes at the sizing check instead of failing deep into training, with the same human choice afterward as Option B. If large scenes turn out to be real in the maintainer's work, the mode gets built with a proven output contract instead of an assumed one, and the sizing check's red zone message can then point at a mode that actually exists. If large scenes never materialize at room to building scale on a 16 gigabyte card at acceptable resolution, nothing was built for nothing, and the plan's Phase 2 language gets corrected to match reality.

**What it costs.** Part 1 is a modest addition: an estimator fitted from monitoring data the project is already collecting, one new planned stage that runs no external tool, and error text. Its risk is a wrong estimate, which is why it may only stop and inform, never reroute, and why its estimates are scored against measured peaks in metadata from the first day. Part 3 is one bounded experiment, hours not days, on the authors' toy data or an existing real splat, with no pipeline code. Part 2 costs exactly what Option A costs, but the cost is only paid when measurements prove it is buying something real. Total risk is the lowest of the three options, and it is the only option that answers the mesh question before asking the maintainer to fund a second pipeline.

---

## 6. Recommendation

**I recommend Option C.**

Reasons, in the order they weighed on me:

1. **It respects no fallbacks without exception.** Nothing in any part of Option C substitutes a tool, a setting, or a route without a human choosing it in a new command. The sizing check can only stop and inform. The mode can only be entered by an explicit flag. The experiment changes no pipeline behavior at all.
2. **The scale evidence does not justify building H3DGS now.** H3DGS was built for thousands to tens of thousands of images over hundreds of meters to kilometers, and its own toy example costs about 5.2 hours on a 48 gigabyte card. splat2world targets rooms to a building from one iPhone video at 2 frames per second. the maintainer has no measured run yet showing a real capture of his exceeding the normal path at the coarsest acceptable resolution. Building a second training system before that measurement exists is speculation, and the Phase 2 monitoring work now running is exactly the instrument that settles it.
3. **The mesh gap is the real blocker, and only Option C confronts it before committing.** H3DGS produces no mesh, its consolidated output feeds nothing downstream, and mesh extraction from its Gaussians by Gaussian Opacity Fields is an unverified assumption (Section 3.5). Options A and B both leave that gap to be discovered after the mode is built or after the user is told to use it. Option C's experiment answers it first, cheaply, with files as evidence.
4. **Option B alone is honest but incomplete, and Option C contains it.** The stop and instruct behavior is right, and Option C keeps it verbatim, once at the sizing check and again if training still fails. What Option C adds is failing in minutes instead of deep into training, and a defined path from "this keeps happening" to "now it is worth building the mode."
5. **Option A alone spends the most for the least certainty.** It builds the full second system immediately, for a need not yet measured, delivering an output contract weaker than the pipeline's core philosophy, geometry first. If the measurements later prove the need, Option C builds the same mode, so nothing is lost by waiting except speculative work.

If the maintainer prefers the simplest possible ruling and does not want the sizing estimator, Option B is the acceptable minimum: it keeps the rule, costs almost nothing, and leaves large scenes explicitly unsupported until he says otherwise. What I recommend against, in any form, is the plan's current language: an automatic switch on a memory threshold. That is the one design that violates the standing rule and hides a weaker output behind a familiar looking command.

Whichever option the maintainer picks, the plan document itself should be corrected in the same decision: the four automatic fallback passages listed in Section 1 should be replaced with the chosen behavior, so the next reader is not handed the conflict again.

---

## 7. Open questions only the maintainer can answer

Kept short, as requested. These are the decisions this proposal cannot make for him.

1. Which option: A, B, or C?
2. If a large scene mode ever exists, is a viewing only output (hierarchy plus per chunk splats, no faithful mesh, no single scene collision mesh) a product you actually want, or is the hybrid mesh output non-negotiable at every scale?
3. What is the coarsest training resolution you will accept for quality? The "needs chunking" test in Section 4.2 is defined relative to that floor, and only you can set it.
4. What is the largest scene you realistically intend to capture: one building, a building plus grounds, or beyond that? H3DGS only starts to make sense at the far end of that range.
5. Are the red zone thresholds in Section 4.2 (stop and inform above 92 percent peak, warn at 80 percent) the numbers you want, or should the stop line be the out of memory failure itself with no percentage threshold?
6. Should the plan document's automatic fallback language be corrected as part of this same ruling, as Section 6 proposes?

---

## 8. Sources

Primary sources, read directly for this proposal:

- Kerbl, Meuleman, Kopanas, Wimmer, Lanvin, Drettakis. "A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets." ACM Transactions on Graphics 43(4), July 2024. Paper (arXiv HTML version 2406.12080v1) and project page: https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/
- Official authors' implementation, including its README with preprocessing, optimization, timings on an RTX A6000 for the 1,500 image toy example, chunk parameters, and viewer video memory budget: https://github.com/graphdeco-inria/hierarchical-3d-gaussians
- splat2world ENGINEERING_PLAN.md version 2.1 (2026-11-29), sections 1, 4, 5, 7, 9, 10, 11, read in the local clone on the maintainer's MacBook.
- splat2world orchestrator.py, SETUP.md, and USAGE.md at commit d76f5ed on branch phase1-orchestrator, read in the local clone on the maintainer's MacBook.
- Gaussian Opacity Fields repository README and mesh extraction sources, for what `extract_mesh.py` loads and assumes about the model it extracts from: https://github.com/autonomousvision/gaussian-opacity-fields

Supporting source, used only to cross-check the method summary, not as evidence for any load bearing claim:

- NerfBaselines method notes for Hierarchical 3DGS, noting that its integration does not include the chunk splitting implementation: https://nerfbaselines.github.io/docs/methods.html

### What I could not verify

Honest limits, so nothing above rests on more than it should:

- I did not run H3DGS, Gaussian Opacity Fields, or splat-transform for this proposal. It is a research and design task, and every performance number above is the authors' own reported number, labeled with the hardware it was measured on, not a measurement of mine.
- I found no documented exporter from the consolidated `.hier` hierarchy to a flat splat file, and no claim in either the H3DGS or the Gaussian Opacity Fields sources that GOF mesh extraction works on another trainer's Gaussians. I state these as "no evidence found in the sources read," not as proof that no such tool exists anywhere. Option C's experiment exists precisely to convert the second of these from an absence of evidence into a measured pass or fail.
- Whether splat-transform accepts an H3DGS chunk point cloud unchanged is inferred from it accepting the standard 3D Gaussian Splatting file format, which is the format Phase 1 already feeds it. It has not been tested with an actual H3DGS chunk file. That is the other half of Option C's experiment.
- Times for the toy example are the repository's stated times. I did not independently reproduce them, and I have not estimated a conversion factor to the RTX 4060 Ti, because no honest basis for one exists yet. The Phase 2 monitoring data will provide the first real basis.
