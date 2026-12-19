# MapSplat test on the GPU workstation vs DVLT/GRAFT + FasterGS (ETH3D bridge)

Date: 2026-12-18. Machine: the GPU workstation, NVIDIA GeForce RTX 4060 Ti, 16,380 MiB.
Licence, one line: MapSplat code Apache 2.0, MapSplat weights CC BY-NC 4.0 inherited from MapAnything-V1.1.
No files in the existing splat2world work folders were changed. The phase7 bridge data was used read-only.

## Setup (all measured / verified on the machine)

- Repository: https://github.com/meharkhurana03/mapsplat cloned to <DATA_ROOT>/nvme1/mapsplat-test/repo
  HEAD = 090183bb382d616668e8d54bf9a63d6b398f04e1 (matches the expected commit).
- Environment: no conda on the GPU workstation, so micromamba 2.10.0 created a Python 3.12 environment
  at <DATA_ROOT>/nvme1/mapsplat-test/env, then the README recipe was followed:
  pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 xformers==0.0.29.post3 (cu124 index),
  then pip install -e ".[mapsplat]".
  Verified imports: torch 2.6.0+cu124 (CUDA available: True), mapanything 1.1.4 (from the cloned repo),
  gsplat 1.5.3, xformers 0.0.29.post3, huggingface_hub 2.2.0.
  System tools used by gsplat on first use: gcc 13.3.0, nvcc 13.0 (V13.0.88). gsplat CUDA extension
  built successfully in 85.08 s (log: logs/step3_driver.log, second run).
- Weights: mehark/mapsplat on Hugging Face, downloaded anonymously (public) by
  MapSplat load_mapsplat("mehark/mapsplat") into <DATA_ROOT>/nvme1/mapsplat-test/hf-cache (4.6 GB).
  First model load took 225.3 s including that download; second load 11.5 s from cache.
- Input probe: all 110 bridge images in
  <DATA_ROOT>/nvme1/splat2world-run/work-phase7/scene/images were listed in sorted order
  (logs/bridge_images_sorted.txt). The first 4 were opened and fully decoded with PIL:
  DSC_1174.JPG, DSC_1175.JPG, DSC_1177.JPG, DSC_1178.JPG, each 6208 x 4137 RGB.
- View selection (deterministic, sorted by filename):
  Input views (indices 0, 27, 55, 82): DSC_1174.JPG, DSC_1206.JPG, DSC_1234.JPG, DSC_1264.JPG.
  Held-out views (indices 13, 41, 69, 96): DSC_1188.JPG, DSC_1220.JPG, DSC_1248.JPG, DSC_1278.JPG.
  Staged in inputs_bridge4/, heldout_bridge4/, inputs_bridge8/ with MANIFEST.txt in inputs_bridge4/;
  every staged copy was opened and decoded with PIL after copying (sizes 6208 x 4137, log: logs/step2.log).
- Reference model: COLMAP sparse model in work-phase7/scene/sparse/0 (110 images, 1 camera,
  SIMPLE_RADIAL, 6208 x 4137, focal 3422.58). Read with pycolmap 4.2.1 from the existing
  fastergs-env (read-only). Camera centres dumped to logs/colmap_scene_sparse0.json.
  Sparse points: 68,626; bounding-box diagonal of the sparse points = 18.6746 COLMAP units
  (logs/scene_extent.json). This diagonal is the scene extent used for the percent errors below.
- GPU: the card was free before the run (212 MiB used, Xorg/gnome only, no other compute job).
  The MapSplat job ran alone in tmux session mapsplat-test.

## First attempt failure (preserved in logs/step3_driver.log)

The first driver run downloaded the weights and completed inference, then failed at the first
render call: gsplat JIT compilation raised "RuntimeError: Ninja is required to load C++ extensions"
because the environment bin directory was not on PATH. Fixed by adding the environment bin
directory to PATH in step3_run.sh and re-running. No model or data substitution was made.

## Run A: MapSplat, 4 input views, feed-forward (driver.py)

Driver: <DATA_ROOT>/nvme1/mapsplat-test/driver.py (infer_gaussians + render + PLY export,
following the README quick start). Log: logs/step3_driver.log (second run). Outputs:
output_bridge4/gaussians.ply, output_bridge4/metrics.json.

- Inference wall time (infer_gaussians only, model already loaded): 0.58 s.
- Whole second driver run (model load 11.5 s + gsplat compile 85.08 s + Run A + Run B): 108.1 s.
- Peak GPU memory: torch allocator peak during Run A inference 7,826 MiB;
  during Run B inference 9,369 MiB; highest nvidia-smi sample during the whole driver run
  13,167 MiB (logs/gpu_mem_poll.log).
- Gaussians: 696,192 (= 4 views x 518 x 336, one per pixel). PLY size: 47,341,472 bytes.
- Processing size: 518 x 336. Predicted focal lengths (fx, pixels at 518 width):
  297.31, 309.04, 294.18, 301.50 (mean 300.51). Scaled to the full 6208 width, view 0 gives
  3,563.12 and the mean gives about 3,601, against the COLMAP reference focal 3422.58
  (about +4.1 percent for view 0). The existing GRAFT refined focal for this scene was
  3422.58 vs reference 3425.62 as previously recorded (see qualification below).
- Render quality at the 4 INPUT views (MapSplat render vs the original image resized to
  518 x 336, per-view PSNR in decibels / L1):
  DSC_1174.JPG 16.13 / 0.0813; DSC_1206.JPG 14.09 / 0.1130; DSC_1234.JPG 12.27 / 0.2187;
  DSC_1264.JPG 21.52 / 0.0554. Mean PSNR 16.00 dB, mean L1 0.1171.

## Pose comparison, Run A vs the COLMAP reference model (pose_compare.py)

Method: similarity (Umeyama) alignment of the 4 MapSplat camera centres to the COLMAP centres
for the same images; rotation errors after applying the same alignment rotation.
Outputs: output_bridge4/pose_compare.json.

- Alignment scale: 0.1182 (MapSplat units are about 8.5 times the COLMAP units for this scene;
  the predicted scale is not the COLMAP scale).
- Position error: median 0.4721 COLMAP units = 2.53 percent of the sparse-point scene extent
  (18.6746); maximum 1.3663 = 7.32 percent.
  Per camera (COLMAP units): DSC_1174 0.4243, DSC_1206 1.3663, DSC_1234 0.5097, DSC_1264 0.4345.
- Rotation error: median 3.67 degrees, maximum 179.52 degrees.
  Per camera: DSC_1174 2.80, DSC_1206 179.52, DSC_1234 3.75, DSC_1264 3.59 degrees.
  The DSC_1206 value is a genuine prediction failure, not an alignment artefact: pairwise
  rotation checks show MapSplat cameras 0, 2 and 3 agree with COLMAP pairwise angles within
  about 1 degree (0-2: 179.09 vs 179.14; 0-3: 23.56 vs 24.16; 2-3: 157.49 vs 156.87), while
  every pair involving camera 1 disagrees (0-1: 154.37 vs 27.14; 1-2: 26.56 vs 152.27;
  1-3: 130.99 vs 50.92). MapSplat placed that one camera with a wrong orientation.

## Run B: held-out views

An 8-view MapSplat run was made on the 4 input + 4 held-out images together
(inputs_bridge8/, sorted order interleaves them). Log and outputs:
output_bridge8/metrics.json, output_bridge4/heldout_metrics.json.

- 8-view inference: 0.87 s, torch peak 9,369 MiB, 1,392,384 Gaussians, PLY 94,682,529 bytes.
- Held-out render PSNR (decibels), rendering the 4-view Gaussian set at the held-out camera
  poses predicted by the 8-view run, vs the original held-out images at 518 x 336:
  DSC_1188 13.63, DSC_1220 12.21, DSC_1248 9.48, DSC_1278 14.14. Mean 12.36 dB.
- The same held-out views rendered from the 8-view model at its own poses (where those views
  were inputs to that run): DSC_1188 13.43, DSC_1220 7.20, DSC_1248 14.71, DSC_1278 18.21.
  Mean 13.39 dB.
- Anomaly, measured: in the 8-view run the renders at its own input views are much worse for
  several views than in the 4-view run (mean over all 8 views 9.56 dB; for example DSC_1206
  drops from 14.09 dB in the 4-view run to 4.86 dB, DSC_1264 from 21.52 to 4.28). The model
  was trained with 4 input views; the 8-view prediction is measurably less consistent on
  this scene. The held-out numbers above therefore use the 8-view run only for its camera
  poses, exactly as briefed, and should be read with this anomaly attached.

## Comparison with the existing DVLT/GRAFT + FasterGS bridge result

Existing measured reference for the full pipeline on this scene (recorded previously, not
re-measured here): refined poses + FasterGS trained on all 110 views, 29.56 dB PSNR vs
COLMAP 28.62 dB; refined pose median position error 0.012 percent of scene extent, rotation
0.083 degrees, focal 3422.58 vs reference 3425.62.

MapSplat in this test: 16.00 dB mean render PSNR at its 4 input views, 12.36 dB at 4 held-out
views, pose median position error 2.53 percent of scene extent, rotation median 3.67 degrees
with one camera at 179.52 degrees, focal about +4.1 percent off at view 0.

Qualification, stated plainly: these PSNR numbers are NOT a like-for-like contest. The
29.56 dB FasterGS number comes from a model TRAINED on all 110 views of this scene,
including the views it was scored on. MapSplat is feed-forward from 4 views with no
training on this scene, at 518 x 336, and its renders are scored at that size. The pose
and focal numbers are closer to like-for-like (same reference model, same percent-of-extent
style), and there the gap is large: about 200 times the median position error of the
refined GRAFT poses, plus one completely wrong camera orientation out of four.

## Files

- Report: <DATA_ROOT>/nvme1/mapsplat-test/REPORT.md
- Driver: <DATA_ROOT>/nvme1/mapsplat-test/driver.py
- Pose comparison: <DATA_ROOT>/nvme1/mapsplat-test/pose_compare.py
- Run scripts: step1_probe_clone.sh, step2_stage_env.sh, step3_run.sh (same folder)
- Logs: <DATA_ROOT>/nvme1/mapsplat-test/logs/ (step1.log, step2.log, step3_driver.log,
  gpu_mem_poll.log, bridge_images_sorted.txt, colmap_scene_sparse0.json,
  colmap_undistorted_sparse.json, scene_extent.json)
- Outputs: output_bridge4/ (gaussians.ply, metrics.json, pose_compare.json,
  heldout_metrics.json), output_bridge8/ (gaussians.ply, metrics.json)
- Manifest: inputs_bridge4/MANIFEST.txt
