# LoopMap accelerated re-test — RUN STATUS (2026-12-16)

Ordered by the user in the main chat 2026-12-16 08:33 MST ("Re-run my
153-frame test with accelerated LoopMap"). One solo run on the GPU workstation
(RTX 4060 Ti, 16 GB), tmux session `loopmap-accel`, claim placed
08:36:39 MST at the measured standing budget 12,046 MiB, released
after the run (see claim-record-accel.txt). All work in
<DATA_ROOT>/nvme1/loopmap-ab/ on the GPU workstation. The Dec 13 outputs in run/
were not overwritten; everything new is in run-accel/.

Licence, one line: FAIR Noncommercial Research License.

## Repo update — DONE

- Before: c9000a8307def5920f118fdb3dc70438f164d3f6
- After:  08f4522114d45e253822280084aba8336fad9a29
  (remote HEAD matched; fast-forward pull, working tree was clean)
- New commits: 08f4522 "Add unified accelerated and memory-efficient
  inference schedules (#13)" and 3977ded "Split SLAM demo preflight
  and keyframe preparation". Diff: 31 files, +6,975 / -485.
- IMPORTANT environment fix: the env's installed loopmap package was
  a NON-editable copy in site-packages, so the pull alone changed
  nothing at runtime (`loopmap.models.accelerated` was missing).
  Reinstalled from the updated repo with
  `pip install --no-deps --force-reinstall ./loopmap`
  (loopmap 1.0.0, same version string, new code). No dependency
  changes in pyproject.toml, so nothing else was installed.
  Triton was already present: triton 3.8.0, and a live probe kernel
  compiled and launched on the RTX 4060 Ti (compute capability 8.9)
  before the run.

## What the accelerated path actually is (read from the new code)

- `loopmap/models/accelerated/` (new): fused_ops.py (fused Triton
  LayerNorm / RoPE / MLP kernels), sparse_ops.py (ASAP3R-style
  cluster-guided importance-sampled global attention with
  Horvitz-Thompson tail correction), schedule.py, config.py.
- `loopmap/models/weight_quantization.py` (new): per-channel INT8
  trunk weights (W8A16) applied at LoopMapper load time.
- Resolved at runtime for this run (printed by the run script and
  recorded in run-accel/run-metrics.json):
  AcceleratedInference(preset='balanced', budget=0.01,
  dense_token_threshold=53248, min_sampled_keys=2560,
  warm_start_kmeans=True, fused_encoder=True,
  precache_bf16_weights=True, seed=31)
  With 153 x 576 = 88,128 global tokens, above the 53,248 dense
  threshold, the sampled global-attention path genuinely ran.
  has_w8a16_weights: True.

## Config vs the Dec 13 baseline

Same: checkpoint (same file, 4,584,798,212 bytes, probe-read OK
before claiming; no new download), 153 staged frames, long side
512, tensor (153, 3, 288, 512), adaptive stopping, chunk_tokens
65,536, host offload with host_offload_above_patches=0.
Deliberate choice: the new "auto" memory schedule would have used
host_offload_above_patches=1,000,000 (no offload at this frame
count). The run instead passed the baseline's exact
MemoryEfficientInference(host_offload_above_patches=0) into
LoopMapper.from_checkpoint, so host offload is identical to the
baseline and acceleration is the only change. Differences that
follow from the new code itself: W8A16 quantization is now the
MemoryEfficientInference default (quantize_weights=True) and is
applied at load, and accelerate="auto" resolves the balanced
accelerated preset instead of the old dense path.
Run script: run_loopmap_accel.py (copy of run_loopmap.py with the
mapper construction above and run-accel/ output paths).

## Results — inference (run-accel/run-metrics.json, run-accel/infer.log)

| Measure | Dec 13 baseline | Dec 16 accelerated | Change |
|---|---|---|---|
| Wall total | 167.96 s | 80.55 s | 2.09x faster |
| Checkpoint load | 17.09 s | 20.10 s | 3.0 s slower (W8A16 quantization at load) |
| Loop (inference passes) | 129.15 s | 39.63 s | 3.26x faster |
| K_stop | 5 | 5 | same |
| Signals | 1.191, 0.355, 0.224, 0.129 | 1.206, 0.359, 0.222, 0.130 | near-identical |
| Torch peak allocated | 8,097.9 MiB | 3,819.1 MiB | 2.12x less |
| Torch peak reserved | 11,852 MiB | 5,430 MiB | 2.18x less |
| Process peak (1 s compute-apps polling) | 12,046 MiB | 5,628 MiB | 2.14x less |
| Card total peak (1 s polling) | 13,482 MiB | 5,881 MiB | — |
| Peak host RSS | 9,503 MiB | 9,503.4 MiB | same |
| PLY points | 22,560,768 | 22,560,768 | identical |

New standing measured peak for the accelerated path: 5,628 MiB
(process, polled the same way as the 12,046 MiB baseline).

## COLMAP export — DONE

loopmap-export-colmap run-accel/scene.npz run-accel/colmap.zip,
unzipped to run-accel/colmap-model/. Verified with pycolmap:
153 cameras, 153 images, 153 of 153 registered, 100,000 points
(the export cap) — identical structure to the Dec 13 export.

## Pose comparison vs COLMAP reference (run-accel/pose-compare.json)

Same reference and method as Dec 13 (Umeyama, scale included):
- Scale: 3.9737 (baseline 3.9727)
- Position median: 0.143 % of scene extent (baseline 0.143 %),
  p90 0.217 % (baseline 0.220 %), max 0.273 % (baseline 0.268 %)
- Rotation median: 0.364 degrees (baseline 0.378), p90 0.445,
  max 0.542
- Focal full-resolution equivalent: 2840.7 / 2846.0 px vs COLMAP
  2844.9 px (within 0.15 %; baseline 2839.1 / 2843.5)

## Pose comparison vs the ORIGINAL LoopMap poses (run-accel/pose-compare-vs-old-loopmap.json)

Direct from the two scene.npz camera_to_world arrays, 153 matched:
- Scale 1.0003; position median 0.015 % of scene extent,
  p90 0.023 %, max 0.054 %
- Rotation median 0.033 degrees, p90 0.046, max 0.064
The accelerated poses are, for practical purposes, the same poses.

## Verdict

Measured end-to-end speedup on this RTX 4060 Ti: 2.09x on total
script wall time (167.96 s to 80.55 s) and 3.26x on the loop
itself (129.15 s to 39.63 s). That lands inside the author's
clarified claim of 2-3x for the full pipeline (the 30x figure is
trunk-only on an A100 and was not expected here). Quality held:
same K_stop, near-identical stopping signals, identical point
count, pose agreement with COLMAP unchanged (0.143 % median) and
direct agreement with the old LoopMap poses at 0.015 % median /
0.033 degrees median. Memory more than halved: the Speed path's
measured peak drops from 12,046 MiB to 5,628 MiB, which also
frees pairing headroom on the 16 GB card. No splat training was
run in this test (not part of the order); the Dec 14 quality vs
speed decision is unaffected on quality and better on speed.
