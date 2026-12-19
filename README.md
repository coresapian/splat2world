# splat2world

Automated, fully local, open-source pipeline that converts iPhone 15 Pro Max video into segmented, collision-ready hybrid assets for Blender and Unreal Engine 5.6/5.7+.

- **High-quality mesh** (TSDF depth fusion from the trained FasterGS splat) is the source of truth for geometry, collisions, navigation, and gameplay.
- **Gaussian splat** provides photoreal visual appearance in Unreal via NanoGS or StarLightGS.
- **Segmentation** (VCAR) enables object-level isolation and editing.

Primary path: COLMAP → FasterGS training (NeRFICG framework) → TSDF depth fusion mesh → VCAR → splat-transform → hybrid export.

Feed-forward front end: `fourk4world_adapter.py` runs 4K4World (3-9 still images, 5 preferred, no per-scene training) and exports into the same output layout (`visuals/scene.ply` master, `web/scene.spz` web copy, rendered videos, `metadata.json` with a `front_end` key). Measured on the RTX 4060 Ti 16 GB target with five 5712x3213 phone images: 1,347,328 Gaussians, 6.13 s of feed-forward reconstruction; the 4K4World default three-base field-of-view mode ran out of graphics memory on this card, so the adapter defaults to the single-base mode and never retries in another mode. See USAGE.md.

Target hardware: NVIDIA RTX 4060 Ti 16 GB.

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

## Documentation

- [Agent guide](AGENTS.md)
- [Repository changelog](CHANGELOG.md)
- [Documentation rules](docs/DOCUMENTATION_RULES.md)
- [Setup guide](SETUP.md)
- [Usage guide](USAGE.md)
- [Validation guide](VALIDATION.md)
- [Engineering plan](ENGINEERING_PLAN.md)
