# SDFleap benchmark against splat2world

Protocol: same scene, same images, same COLMAP camera poses, same evaluation for both sides.

- Scene: Skoltech3D `dragon` (prepared subset supplied by SDFleap; ground truth exists).
- Side A: SDFleap, `configs/skoltech3d.json`:
  `python scripts/reconstruct.py --scan data/skoltech3d/scans/dragon --config configs/skoltech3d.json --out out/skoltech3d/dragon`
- Side B: splat2world path on the identical scan: FasterGS training at 30,000 iterations in the NeRFICG framework, then this repo's `tsdf_mesh.py` (image scale factor 0.5, depth opacity threshold 0.5, voxel length 0.0 = derived from robust scene extent, the orchestrator defaults).
- Evaluation: SDFleap `scripts/eval_skoltech3d/run_eval.py` on both meshes. Supplementary protocol: 0.5 mm F1 threshold, visibility from the 100 input cameras, 0.25 mm voxel sampling.
- Hardware: the GPU workstation, NVIDIA GeForce RTX 4060 Ti 16 GB. Everything staged on the fast drive `<DATA_ROOT>/nvme1/sdfleap-bench`. GPU memory polled once per second during each GPU stage; measured peaks recorded in RESULT.md.
- GPU claim: `sdfleap-bench`, provisional budget 12,288 MiB, solo run.
- Weights, datasets and meshes stay local on the GPU workstation only; nothing but scripts and records are committed here.

Scripts in this folder are the exact harness scripts used on the GPU workstation.
