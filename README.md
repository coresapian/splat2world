# splat2world

Automated, fully local, open-source pipeline that converts iPhone 15 Pro Max video into segmented, collision-ready hybrid assets for Blender and Unreal Engine 5.6/5.7+.

- **High-quality mesh** (TSDF depth fusion from the trained FasterGS splat) is the source of truth for geometry, collisions, navigation, and gameplay.
- **Gaussian splat** provides photoreal visual appearance in Unreal via NanoGS or StarLightGS.
- **Segmentation** (VCAR) enables object-level isolation and editing.

Primary path: COLMAP → FasterGS training (NeRFICG framework) → TSDF depth fusion mesh → VCAR → splat-transform → hybrid export.

Target hardware: NVIDIA RTX 4060 Ti 16 GB.

Full design: [ENGINEERING_PLAN.md](ENGINEERING_PLAN.md) (v2.1, 2026-11-29)

## Status

Phase 1 built on 2026-11-29: `orchestrator.py` runs the minimal pipeline
end to end (COLMAP → FasterGS train → TSDF mesh → splat-transform
collision mesh), with unit tests in `tests/`. It has not yet been run
against a real capture on the 4060 Ti machine.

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
