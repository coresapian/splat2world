# splat2world

Automated, fully local, open-source pipeline that converts iPhone 15 Pro Max video into segmented, collision-ready hybrid assets for Blender and Unreal Engine 5.6/5.7+.

- **High-quality mesh** (Gaussian Opacity Fields, or SuGaR) is the source of truth for geometry, collisions, navigation, and gameplay.
- **Gaussian splat** provides photoreal visual appearance in Unreal via NanoGS or StarLightGS.
- **Segmentation** (VCAR) enables object-level isolation and editing.

Primary path: COLMAP → GOF (train + extract mesh) → VCAR → splat-transform → hybrid export.

Target hardware: NVIDIA RTX 4060 Ti 16 GB.

Full design: [ENGINEERING_PLAN.md](ENGINEERING_PLAN.md) (v2.1, 2026-11-29)

## Status

Repository created locally on 2026-11-29 from the engineering plan. No pipeline code yet.

Roadmap (from the plan):
1. Phase 1: Minimal orchestrator (COLMAP → GOF train → GOF extract_mesh → splat-transform)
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
