# Engineering Plan: Automated Open-Source Local Pipeline
## Faithful Geometry Gaussian Splatting → Segmented, Collision-Ready Hybrid Assets

**Version**: 2.1
**Date**: 2026-11-29
**Target Hardware**: NVIDIA RTX 4060 Ti 16 GB
**Capture Source**: iPhone 15 Pro Max video
**Target Destinations**: Blender (editing) + Unreal Engine 5.6/5.7+ (game-ready maps)
**Core Priorities**:
1. Faithful, editable geometry
2. Maximum automation (programmatic / CLI-driven)
3. 16 GB VRAM compatibility
4. Segmented + collision-ready hybrid output (high-quality mesh + photoreal splat)

---

## 1. Executive Summary

This plan defines a fully local, open-source, highly automated pipeline that converts iPhone video into game-ready assets for Blender and Unreal Engine.

**Primary output philosophy (Hybrid)**:
- **High-quality mesh** (from GOF or SuGaR) = source of truth for geometry, collisions, navigation, and gameplay.
- **Gaussian splat** = photoreal visual appearance rendered via NanoGS or StarLightGS in Unreal.
- **Segmentation** (VCAR) enables object-level isolation and editing.

The pipeline is designed to run end-to-end with a Python orchestrator, falling back to chunked training only when the 16 GB VRAM budget is exceeded.

---

## 2. Goals & Success Criteria

### Goals
- Produce faithful, editable surface geometry suitable for collisions and gameplay.
- Maintain photoreal visual quality via Gaussian splatting.
- Support object-level segmentation.
- Maximize automation and minimize manual intervention.
- Stay within 16 GB VRAM for typical room-to-building scale scenes.

### Success Criteria
- Collision mesh is walkable and has no major holes in navigable areas.
- Extracted mesh closely matches real-world geometry (visual inspection + optional metric evaluation).
- Pipeline can be launched with a single command or short Python script.
- Segmented objects can be isolated and re-exported.
- Assets import cleanly into Blender and Unreal.

---

## 3. Hardware & Software Constraints

- **GPU**: RTX 4060 Ti 16 GB (hard limit)
- **System RAM**: 32 GB+ recommended
- **OS**: Windows or Linux (CUDA required)
- **Capture**: iPhone 15 Pro Max video (good overlap, preferably controlled lighting)
- **Engines**: Blender 4.x / 5.3+ and Unreal Engine 5.6 / 5.7+

---

## 4. Recommended Technology Stack

| Stage                  | Primary Tool                          | Role                              | Notes |
|------------------------|---------------------------------------|-----------------------------------|-------|
| SfM                    | COLMAP (scripted)                     | Camera poses + sparse cloud       | Postshot/RealityScan as alternative |
| Training + Mesh        | **Gaussian Opacity Fields (GOF)**     | Faithful geometry + mesh extraction | Top priority for geometry |
| Alternative Mesh       | SuGaR or 2DGS / 2D-SuGaR              | Surface-aligned mesh              | Strong fallback |
| Large Scenes           | Hierarchical 3D Gaussians             | Chunked training                  | VRAM fallback |
| Segmentation           | VCAR                                  | Training-free view-based SAM      | Post-training |
| Collision              | splat-transform                       | Voxelization + collision mesh     | Highly programmatic |
| UE Visuals             | NanoGS or StarLightGS                 | Photoreal splat rendering         | Hybrid with mesh |
| Editing (optional)     | Blender 5.3 native + KIRI 3DGS Render | Cleanup & export                  | Manual only if needed |

**Primary Path**: COLMAP → **GOF** (train + extract mesh) → VCAR → splat-transform → Hybrid export.

---

## 5. Pipeline Architecture

```
iPhone Video
↓
[1] SfM (COLMAP)
↓
[2] GOF Training                          ← Faithful geometry regularization
↓
[3] GOF Mesh Extraction (Marching Tetrahedra)
↓
[4] Optional Hierarchical chunking (if VRAM exceeded)
↓
[5] VCAR Segmentation (on Gaussians)
↓
[6] splat-transform Collision Mesh
↓
[7] Automated post-processing
↓
Outputs:

- high_quality_mesh.glb / .ply
- collision_mesh.glb
- scene.ply (for NanoGS / StarLightGS)
- segmented_objects/*.ply
- metadata.json
```

---

## 6. Detailed Stage Specifications

### Stage 1: Capture & Structure-from-Motion
- Input: iPhone 15 Pro Max video
- Tool: COLMAP (fully scriptable)
- Output: COLMAP sparse model
- Automation: Bash/Python wrapper around COLMAP feature extraction, matching, and mapper

### Stage 2–3: Faithful Geometry (Core)
**Gaussian Opacity Fields (GOF)**
Repo: https://github.com/autonomousvision/gaussian-opacity-fields

- Training includes geometry regularization.
- Mesh is extracted directly from the opacity field level set using adaptive Marching Tetrahedra.
- Fully scriptable via `train.py` and `extract_mesh.py`.

**Example commands**:
```bash
python train.py -s <colmap_path> -m <model_path> --iterations 30000
python extract_mesh.py -m <model_path> --iteration 30000
```

**Strong alternatives**:

- **SuGaR** (https://github.com/Anttwo/SuGaR): Surface-aligned Gaussians + Poisson reconstruction. Excellent mesh quality and has a Blender addon.
- 2DGS / 2D-SuGaR: Strong surface accuracy.

### Stage 4: Large Scene Handling (Conditional)

- Tool: Hierarchical 3D Gaussians (https://github.com/graphdeco-inria/hierarchical-3d-gaussians)
- Trigger: Training or densification approaches 16 GB VRAM limit.
- Method: Spatial chunking + independent training + hierarchy consolidation.
- The orchestrator should automatically detect and switch to this path.

### Stage 5: Segmentation

- Tool: VCAR (https://github.com/DDKK0526/VCAR)
- Type: Training-free, multi-view SAM-based with view completeness and axis-aware boundary refinement.
- Can be driven programmatically.
- Output: Per-object Gaussian subsets.

### Stage 6: Collision Mesh Generation

- Tool: splat-transform (https://github.com/playcanvas/splat-transform)
- Fully CLI and library driven.
- Supports cluster filtering, navigable-space carving, and both smooth (marching cubes) and watertight face modes.

**Example**:

```bash
splat-transform scene.ply \
  --filter-cluster --seed-pos 0,1.6,0 \
  output.voxel.json \
  --voxel-external-fill --voxel-carve \
  --collision-mesh smooth
```

### Stage 7: Hybrid Deployment

- **Unreal Engine**:
  - Import high-quality or collision mesh for gameplay and collisions.
  - Import `scene.ply` into **NanoGS** (efficient Nanite-style LOD) or **StarLightGS** (relighting + GBuffer integration).
- **Blender**:
  - Native 5.3+ support for PLY/SPZ.
  - KIRI 3DGS Render addon for stronger editing if manual cleanup is required.
- Note: NanoGS is a Unreal Engine plugin only (not a Blender plugin). The included `tile_slicer.py` can still be used independently for large scenes.

-----

## 7. Automation Layer

A Python orchestrator script is the recommended control plane. It should:

1. Accept a video or image folder as input.
2. Run SfM → GOF training → mesh extraction.
3. Monitor VRAM usage and automatically fall back to Hierarchical chunking if needed.
4. Run VCAR segmentation (optional flag).
5. Generate collision mesh with splat-transform.
6. Perform basic automated cleanup (outlier removal, small component filtering).
7. Write a structured output directory + `metadata.json` containing:
- Gaussian count
- Mesh triangle count
- Processing times
- Seed points and parameters used
- VRAM peaks

-----

## 8. Output Specification

```
output/
├── geometry/
│   ├── high_quality_mesh.glb          # Primary faithful mesh (GOF/SuGaR)
│   └── collision_mesh.glb             # Optimized for Unreal collision
├── visuals/
│   └── scene.ply                      # For NanoGS / StarLightGS
├── segmentation/
│   └── object_*.ply                   # Optional
└── metadata.json
```

-----

## 9. VRAM Budget Strategy (4060 Ti 16 GB)

- Prefer GOF with moderate image resolution and densification controls.
- Orchestrator monitors GPU memory.
- Automatic fallback to Hierarchical 3D Gaussians chunk training.
- Runtime in Unreal: Use NanoGS `gs.MaxRenderBudget` and the included tile slicer for very large scenes.

-----

## 10. Risks & Mitigations

|Risk                   |Mitigation                                     |
|-----------------------|-----------------------------------------------|
|OOM during training    |Hierarchical chunking + resolution controls    |
|Poor mesh quality      |Use GOF or SuGaR (geometry-aware training)     |
|Holes in collision     |splat-transform carving + optional Blender pass|
|Segmentation leakage   |VCAR refinement + light manual cleanup         |
|Lighting mismatch in UE|Prefer StarLightGS for relighting              |

-----

## 11. Implementation Roadmap

1. **Phase 1**: Build minimal orchestrator (COLMAP → GOF train → GOF extract_mesh → splat-transform).
2. **Phase 2**: Add VRAM monitoring and Hierarchical fallback.
3. **Phase 3**: Integrate VCAR for automated segmentation.
4. **Phase 4**: Add quality checks and metadata generation.
5. **Phase 5**: Validate on real iPhone captures and tune parameters for the 4060 Ti.

-----

## 12. Key Repositories

- GOF: https://github.com/autonomousvision/gaussian-opacity-fields
- SuGaR: https://github.com/Anttwo/SuGaR
- Hierarchical 3D Gaussians: https://github.com/graphdeco-inria/hierarchical-3d-gaussians
- VCAR: https://github.com/DDKK0526/VCAR
- splat-transform: https://github.com/playcanvas/splat-transform
- NanoGS: https://github.com/TimChen1383/NanoGaussianSplatting
- StarLightGS: CoSTAR National Lab (open-source UE plugin)

-----

**This plan delivers a practical, highly automated, geometry-first open-source pipeline that respects the 16 GB VRAM limit while producing segmented, collision-ready hybrid assets for Blender and Unreal Engine.**
