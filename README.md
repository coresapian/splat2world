<p align="center">
  <img src="assets/readme-banner.png" alt="splat2world — coresapian inc." width="100%">
</p>

<h1 align="center">splat2world</h1>

<p align="center"><strong>Walk a room with a phone. Get back a world you can collide with.</strong></p>

<p align="center">
  An automated, fully local pipeline that turns iPhone 15 Pro Max video into segmented,
  collision-ready hybrid assets for Blender and Unreal Engine 5.6/5.7+.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?style=flat-square">
  <img alt="License: MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-orange?style=flat-square">
  <img alt="Target GPU: NVIDIA RTX 4060 Ti 16 GB" src="https://img.shields.io/badge/GPU-RTX_4060_Ti_16_GB-76B900?style=flat-square">
  <img alt="Output: Blender and Unreal Engine 5.6/5.7+" src="https://img.shields.io/badge/Output-Blender_%2B_Unreal_5.6%2F5.7%2B-444444?style=flat-square">
</p>

## What comes out the other end

A capture goes in as video. What comes back is built for a game engine, not just for looking at:

- **A mesh that tells the truth** — TSDF depth fusion from the trained FasterGS splat produces the high-quality mesh that owns geometry, collisions, navigation, and gameplay.
- **A splat that does the looking** — the Gaussian splat carries the photoreal appearance in Unreal, via NanoGS or StarLightGS.
- **Objects you can pick up** — VCAR segmentation isolates objects so they can be edited on their own, instead of being baked into one lump of scene.
- **An export layout, not a pile of files** — `geometry/` (mesh and collision GLBs), `visuals/scene.ply`, `segmentation/object_*.ply`, and a `metadata.json` that records what the run actually did.
- **Checks before you trust it** — quality checks read the outputs the pipeline produced; a missing tool or a failed stage stops the run and names itself. Nothing is silently substituted.

<p align="center">
  <img src="blender-verification/Lucy100k-blender.png" alt="Lucy100k mesh converted to GLB and rendered in Blender" width="420">
</p>

<p align="center"><em>Proof the export end holds up: the Lucy100k verification mesh, converted to GLB and rendered in Blender with exact counts (see <a href="blender-verification/README.md">blender-verification</a> and <a href="VALIDATION.md">VALIDATION.md</a>). A fixture, not a pipeline capture.</em></p>

## The route the frames take

```text
iPhone video
  → COLMAP poses
  → FasterGS training (NeRFICG)
  → TSDF depth-fusion mesh
  → VCAR segmentation
  → splat-transform collision mesh
  → hybrid export for Blender / Unreal
```

There is also a feed-forward front door: `fourk4world_adapter.py` runs 4K4World on 3–9 still images (5 preferred, no per-scene training) and lands in the same output layout. It exports into the same output layout (`visuals/scene.ply` master, `web/scene.spz` web copy, rendered videos, `metadata.json` with a `front_end` key). Measured on the target card with five 5712×3213 phone images: 1,347,328 Gaussians in 6.13 s of feed-forward reconstruction; the 4K4World default three-base field-of-view mode ran out of graphics memory on this card, so the adapter defaults to the single-base mode and never retries in another mode. See [USAGE.md](USAGE.md).

Everything runs locally, tuned around one specific machine class: an **NVIDIA RTX 4060 Ti with 16 GB** of video memory.

## First walkthrough: dry run before you commit

The orchestrator is a single Python file using only the standard library; the heavy lifting is done by external tools it checks for up front (COLMAP, ffmpeg, FasterGS/NeRFICG, and friends — [SETUP.md](SETUP.md) walks the whole bench). Before any real run, print the exact command for every stage without executing any of them:

```bash
python orchestrator.py --input capture.mov --output-dir output --nerficg-dir /path/to/NeRFICG --dry-run
```

Read the printed commands, check the paths and settings, then run it for real. [USAGE.md](USAGE.md) covers the real run, pose-source options, segmentation, and how to read the outputs.

## Where it stands

Honestly: built, not yet battle-tested on a real capture. `orchestrator.py` runs the minimal pipeline end to end (COLMAP → FasterGS train → TSDF mesh → splat-transform collision mesh) with unit tests in `tests/`, and Phase 1 is awaiting its real-capture run. VRAM monitoring, VCAR segmentation, and quality checks are in; validation on real iPhone captures is the road ahead. The full status and roadmap are below.

---

## The long version

Everything after this line is the technical record: method scope, status, outputs, depth validation, documentation, and the physics settle step.

## Method scope

This pipeline owns scene-scale reconstruction: walkthrough video to
Gaussian splat plus TSDF mesh, COLMAP -> FasterGS. Two neighbouring
jobs belong to other codebases, settled by the Digital Twin
Catalog benchmark (Mallard ring 1, one reporter, identical inputs):

- **Object meshes** (single object, posed multi-view capture): SAM 3D-V
  with the local split-decode adapter. It beat 4DAnything on every
  scored column (F-score 0.7437 against 0.7102, Chamfer 0.7841 against
  0.8859) and reproduced its published numbers locally.
- **Dynamic video-to-4D**: 4DAnything, in the video-to-4d project.
  SAM 3D-V has no temporal mode and is not a candidate there.

Neither result changes this pipeline: neither method produces
scene-scale splats.

Full design: [the engineering plan](ENGINEERING_PLAN.md)

## Status

`orchestrator.py` runs the minimal pipeline end to end (COLMAP → FasterGS train → TSDF mesh → splat-transform collision mesh), with unit tests in `tests/`.

- Setup on the target machine: [SETUP.md](SETUP.md)
- Running it and reading the outputs: [USAGE.md](USAGE.md)

Roadmap (from the plan):
1. Phase 1: Minimal orchestrator (COLMAP → FasterGS train → TSDF mesh → splat-transform) — built, awaiting a real-capture run
2. Phase 2: VRAM monitoring and Hierarchical 3D Gaussians fallback
3. Phase 3: VCAR automated segmentation
4. Phase 4: Quality checks and metadata generation
5. Phase 5: Validate on real iPhone captures and tune for the 4060 Ti

## Outputs

```
output/
├── geometry/
│   ├── high_quality_mesh.glb
│   └── collision_mesh.glb
├── visuals/
│   └── scene.ply
├── segmentation/
│   └── object_*.ply
└── metadata.json
```

## Depth validation and gated fill

Monocular depth never replaces splat-rendered depth in this pipeline.
It is used in two restricted roles, both implemented by the shared
gating module `depth_validation_gating.py`, which now lives in this
repository (it previously existed only in the run deployment, beside
the TSDF stage):

- **Validation.** The candidate depth is cross-checked against splat
  depth on high-opacity pixels. Pixels where the splat sits far in
  front of the candidate, or where the two disagree severely, are
  flagged as likely floaters and can be masked out before fusion.
- **Gated fill.** Pixels the splat does not cover confidently
  (accumulated opacity below 0.5) may be filled from the candidate
  depth, only where the candidate is valid, inside the scene depth
  range, away from depth edges, above the confidence threshold, and
  never on sky.

One global scale reconciles the candidate against the splat across
all views; per-view scales are reported only as a drift diagnostic
and are never applied.

Depth Pro 2 is wired through that gating by `depthpro2_runner.py`.
It runs the shared Depth Pro 2 adapter over a folder of scene images
and writes a depth bundle in the saved-intermediates format (per-view
depth in metres, sky mask, and `index.json`), which
`gate_depth_bundle` then passes to the gating with the depth source
recorded as depth-pro-2. Enable it with the optional dependency:

```bash
pip install -e ".[depthpro2]"
splat2world-depthpro2 <image-folder> -o <depth-bundle-folder>
```

No adapter code, upstream code, or model weights are stored in this
repository; the weights download at run time on the first run. The
Depth Pro 2 model weights are licensed for research purposes only.

Installing for a real run takes one more step than the line above.
The adapter repository is private and the dependency URL is
git+https, so the machine needs HTTPS access to it: a GitHub token
or credential helper for the coresapian organization (an SSH key
alone does not authenticate an HTTPS clone). The model package
itself comes from the adapter's upstream extra, pinned inside the
adapter:

```bash
pip install "depth-pro-2-adapter[upstream] @ git+https://github.com/coresapian/depth-pro-2-adapter@1f3833f2aa58ab507235d89ab7228fc43a8b43a6"
```

Weights download at run time from Apple's content delivery network
(no credential needed) or the public Hugging Face repository
apple/DepthPro2; set HF_TOKEN only if your Hugging Face setup
requires authentication. The runner allowlists the four upstream
model tiers (depthpro2-s, depthpro2-b, depthpro2-l, depthpro2-h).
The default tier's checkpoint and the shared focal checkpoint are
pinned by SHA-256 in `depthpro2_runner.py`, measured from the
downloaded weights: a cached file that does not match its pin
refuses the run before any image is processed, and every bundle
index records the per-file verification state. Only the default
tier is pinned today: the other three tiers are recorded by
identity and run unverified, with the warning printed before and
after the run and recorded in the index, until their weights have
been downloaded and measured on a machine here. A tier's hash is
pinned only from weights actually in hand, never from a
published value. The pinned tier has a first run of its own
kind: on a machine where its weights have not been downloaded
yet, the first run downloads them and runs unverified, with the
warning printed before and after; the pin gates every run from
the second one on.

## Documentation

- [Agent guide](AGENTS.md)
- [Repository changelog](CHANGELOG.md)
- [Documentation rules](docs/DOCUMENTATION_RULES.md)
- [Setup guide](SETUP.md)
- [Usage guide](USAGE.md)
- [Validation guide](VALIDATION.md)
- [Engineering plan](ENGINEERING_PLAN.md)

## Physics settle step (Physika)

`splat2world-physics` drops one reconstructed mesh onto a floor with the
Physika engine, through the shared `physika-adapter` package. Install the
extra with `pip install -e ".[physics]"`, then run
`splat2world-physics prop-prototype/truck_target.ply --material steel -o physics-out`.
Test: `python -m pytest tests/test_physics_settle.py -v`.

---

## License

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](LICENSE).

<p align="center"><em>splat2world — coresapian inc. Protect the CORE.</em></p>
