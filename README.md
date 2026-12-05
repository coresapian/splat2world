# splat2world

Automated, fully local, open-source pipeline that converts iPhone 15 Pro Max video into segmented, collision-ready hybrid assets for Blender and Unreal Engine 5.6/5.7+.

- **High-quality mesh** (TSDF depth fusion from the trained FasterGS splat) is the source of truth for geometry, collisions, navigation, and gameplay.
- **Gaussian splat** provides photoreal visual appearance in Unreal via NanoGS or StarLightGS.
- **Segmentation** (VCAR) enables object-level isolation and editing.

Primary path: COLMAP → FasterGS training (NeRFICG framework) → TSDF depth fusion mesh → mesh cleanup → PLY to GLB conversion → VCAR segmentation (only with `--segment`) → splat-transform → hybrid export.

Target hardware: NVIDIA RTX 4060 Ti 16 GB.

Full design: [ENGINEERING_PLAN.md](ENGINEERING_PLAN.md) (v2.1, 2026-11-29)

## Status

All phases are built and merged, and the pipeline has run end to end
on a real capture on the 4060 Ti machine (see SETUP.md):
COLMAP → FasterGS train (with VRAM monitoring) → TSDF mesh → mesh
cleanup → PLY to GLB conversion → VCAR segmentation (opt-in, with
`--segment`) → splat-transform collision mesh → Phase 4 quality
checks, which write their verdict into `metadata.json` whether the
run passes or fails. `validate.py` grades a finished run
independently against [VALIDATION.md](VALIDATION.md).

- Setup on the target machine: [SETUP.md](SETUP.md)
- Running it and reading the outputs: [USAGE.md](USAGE.md)
- The metadata record: [METADATA.md](METADATA.md)

Phases:
1. Minimal orchestrator (COLMAP → FasterGS train → TSDF mesh → splat-transform) — built, run live
2. VRAM monitoring — built. (The plan's Hierarchical 3DGS chunking
   fallback on VRAM exceed was deliberately not built; see USAGE.md.)
3. VCAR automated segmentation — built, opt-in with `--segment`
4. Quality checks and metadata generation — built
5. Validation harness (`validate.py`) — built
6. PLY to GLB conversion (the GLB is the primary mesh) — built
7. Mesh cleanup — built

## Outputs

```
output/
├── geometry/
│   ├── high_quality_mesh.glb
│   ├── high_quality_mesh.ply
│   ├── collision_mesh.glb
│   ├── scene.voxel.json
│   └── scene.voxel.bin
├── visuals/
│   ├── scene.ply
│   └── scene.spz          (web copy, when generated)
├── segmentation/
│   └── object_*.ply
└── metadata.json
```
