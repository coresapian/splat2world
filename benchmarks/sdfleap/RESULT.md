# SDFleap vs splat2world: RESULT

Licence: SDFleap is under the NVIDIA Source Code License (non-commercial research and evaluation use).

## Verdict

On Skoltech3D dragon, measured with SDFleap's own evaluation (0.5 mm F1, visibility from the 100 input cameras, 0.25 mm voxel sampling), SDFleap's mesh is far more accurate than splat2world's FasterGS + TSDF mesh from the same images and the same COLMAP camera poses: F1 78.99 against 24.51. SDFleap wins on precision and recall by more than 50 points each. splat2world wins on speed and memory: its whole pipeline took 407 seconds and peaked at 4,407 MiB, against 1,702 seconds and 7,327 MiB for SDFleap. Caveats: this is one object scene, the scene class SDFleap is built for; the paper's own Tanks and Temples results are much weaker, so this does not prove SDFleap wins on rooms or buildings. SDFleap's paper numbers were measured on an RTX 5090; everything here was measured on an RTX 4060 Ti 16 GB, where SDFleap auto-selected its low-VRAM mode. The splat2world mesh was evaluated after the pipeline's own Phase 7 cleanup, exactly as the pipeline delivers it; the raw TSDF mesh counts are recorded below.

## Head to head (Skoltech3D dragon, same scan, same eval)

| | SDFleap | splat2world (FasterGS + TSDF) |
| --- | --- | --- |
| F1 at 0.5 mm | 78.99 | 24.51 |
| Precision | 79.73 | 22.63 |
| Recall | 78.25 | 26.72 |
| Wall time, full pipeline | 1,774 s (tool-reported total 1,701.8 s) | 406.8 s (train 248.5 + TSDF 157.1 + cleanup 1.2) |
| Peak VRAM (1 s polling) | 7,327 MiB | 4,407 MiB |
| Mesh vertices / faces | 21,618,380 / 43,215,426 | 295,493 / 555,823 (cleaned) |

Eval script output, exactly as printed:
- SDFleap mesh: `dragon P=79.73 R=78.25 F=78.99 (133 s)`; JSON: precision 79.73273964590882, recall 78.25443145932739, fscore 78.98666918377872, tau_mm 0.5, points 2026188, judgeable 1979942, seconds 132.6.
- splat2world mesh: `dragon P=22.63 R=26.72 F=24.51 (41 s)`; JSON: precision 22.634733027215226, recall 26.715994744485165, fscore 24.506605511283684, tau_mm 0.5, points 2501651, judgeable 2358349, seconds 41.3.

## Environment

- ai-gpu: NVIDIA GeForce RTX 4060 Ti, 16,380 MiB; driver 595.99.02 (reports CUDA 13.2); system nvcc CUDA 13.0; CUDA 12.8 toolkit also present at /home/data/nvme1/cuda-12.8.
- SDFleap commit: 2f825f54b495c505dc07e8aeb2d8b7c8601c9535. Its setup.sh completed with exit 0; verify printed `sdfleap check OK: numpy 1.26.4 torch 2.11.0+cu128 transformers 5.20.2`.
- splat2world: branch `sdfleap-benchmark` from main at 62760b7. The Mac repo's orchestrator.py, tsdf_mesh.py and shared_parsers.py were used, with gaussio.py and gausscam.py from the splat-packages repo placed beside them (the standalone splat-packages install into the ai-gpu Python that was already an open item).
- Side B environment note: the existing fastergs-env on ai-gpu lives on the slow coldstore share and copying it ran at about 0.9 MB/s, so a fresh conda env `fgsbench` was built on the fast drive instead, mirroring fastergs-env's recorded package set (torch 2.15.0+cu132, torchvision 0.29.2+cu132, gsplat 1.5.3, open3d 0.19.0, pycolmap 4.2.1). The NeRFICG framework code and the ai-gpu train.py adapter were staged on the fast drive; the adapter's only change is REAL_NERFICG pointing at the staged clone. Framework CUDA extensions were built with the system CUDA 13.0 toolkit (the 12.8 toolkit is rejected by torch 2.15's build check, and one extension compiled against torch 2.8 failed to load with an undefined CUDA symbol, which the torch upgrade fixed). Missing plain dependencies installed as they were named by errors: munch 4.0.0, jax 0.10.2, OpenEXR 3.5.5, and others logged in logs/env-build.log and the install logs on ai-gpu. gsplat's JIT compiler first detected a wrong architecture (10.1); the TSDF leg was rerun with TORCH_CUDA_ARCH_LIST=8.9 pinned.
- One execution-risk notice fired during the NeRFICG extension installs; per standing instruction it was reported here and the authorized work continued.

## Dataset

Google Drive subset zip download ran at about 450 kB/s (431 MB of 4.76 GB in 12 min) and was abandoned for the README fallback route: `sk3d_fetch.py` for dragon only (105 files, 0.68 GB) plus `sk3d2colmap.py` (100 views, 2357x1946, sparse/0 built in 118 s). The fetch was run through a copy of the script with the mirror list reduced to the Yandex mirror only, because the second mirror (skoltech3d.appliedai.tech) failed every connection and its retries stalled the download; the copy is saved here as sk3d_fetch_yandex.py. SHA-256 read pass over all 105 staged dataset files before claiming. Depth Anything 3 Giant weights: the first in-run download through hf-xet stalled at 2.8 GB; weights were then downloaded with `hf download depth-anything/DA3-GIANT-1.1` with xet disabled into the fast-drive HF_HOME, exit 0, model.safetensors 5,422,814,644 bytes, SHA-256 read pass 1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001 (matches the blob hash). The harness sets HF_HUB_DISABLE_XET=1.

## GPU claim

`sdfleap-bench` via gpu-claim.sh at 18:47 MST, released 19:56 MST. Provisional budget 12,288 MiB, solo. Measured peaks: Side A 7,327 MiB, Side B 4,407 MiB, so the standing budget for a repeat of this benchmark is 7,327 MiB. Queue position was behind the 360-JEPA segmentation probe; its claim never appeared in repeated live checks from 17:31 to 18:47 MST. The only claim record present in that window was 360jepa-c, whose training process finished before this claim, and the card was verified idle (317 MiB, no compute processes) at claim time and again after release (272 MiB, 0 percent, no compute processes), well clear of the 23:30 MST SPHERE window.

## Side A: SDFleap

Command: `python scripts/reconstruct.py --scan data/skoltech3d/scans/dragon --config configs/skoltech3d.json --out out/skoltech3d/dragon`
- rc=0, wall 1,774 s. Tool-reported stages: prepare about 28.5 s (total minus train stages), SDF pretrain 20.647 s, background pretrain 6.290 s, rgb 48.121 s, main 1,584.829 s, mesh extraction 13.332 s, total_seconds 1,701.768.
- VRAM mode: `[prepare] vram_mode=low (explicit, gpu=16.0 GiB)` (auto-selected for a 16 GB card). Peak VRAM measured 7,327 MiB.
- Outputs: out/skoltech3d/dragon/mesh.ply (784 MB, 21,618,380 vertices, 43,215,426 faces), mesh_pretrain.ply, final.msgpack.

## Side B: splat2world

FasterGS training through the NeRFICG adapter with the orchestrator's generated config (Colmap dataset on the scan, IMAGE_SCALE_FACTOR 0.5, APPLY_PCA false, 30,000 iterations), then the repo's tsdf_mesh.py (scale 0.5, opacity threshold 0.5, voxel length 0.0, derived as robust extent 8.000 / 512 = 0.01563, truncation 0.06250), then the orchestrator's Phase 7 cleanup on the exported mesh.
- Layout substitution, recorded: work/scene_undistorted is a symlink to the SDFleap scan directory, because its images are already undistorted PINHOLE with sparse/0 poses, so the COLMAP image_undistorter stage has nothing to do. Same images, same poses as Side A.
- Training: done in 248.5 s (orchestrator stage timer). Splat: 102,865 Gaussians, final.ply 24,277,690 bytes.
- TSDF: 157.1 s, 100 views. Raw mesh 350,787 vertices / 615,059 faces. Cleanup 1.2 s: 7,815 components to 2, small-component removal dropped 55,294 vertices / 59,236 faces, no outliers removed. Exported mesh 295,493 vertices / 555,823 faces.
- Peak VRAM measured 4,407 MiB (training leg; the TSDF leg peaked at 486 MiB in its own polling log).

## Where everything lives

- ai-gpu: /home/data/nvme1/sdfleap-bench (SDFleap clone, data, outputs, logs, claim-record.txt, harness). Side B under /home/data/nvme1/sdfleap-bench/sideb.
- This repo, branch sdfleap-benchmark, folder benchmarks/sdfleap: this file, README.md, and the harness scripts actually used (run_bench.sh, run_sideb.py, run_sideb_tsdf.py, vram_poll.sh, sk3d_fetch_yandex.py).
- Weights, dataset and meshes stay on ai-gpu only and are not in git.
