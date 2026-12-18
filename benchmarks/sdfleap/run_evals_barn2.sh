#!/bin/bash
# Both Barn evals against the real laser ground truth (tnteval env, CPU).
# Environment requirements found 2026-12-15 (the eval JIT-builds the
# nvdiffrast torch extensions on first use):
#  - env bin on PATH, else "Ninja is required".
#  - CUDA_HOME=/usr/local/cuda (system CUDA 13.0): with only the env nvcc
#    on PATH, torch derives CUDA_HOME from the conda env and the build
#    misses cuda_runtime.h.
#  - CPATH/LIBRARY_PATH/LD_LIBRARY_PATH covering the tnteval env include
#    and lib dirs: EGL/egl.h and libEGL for the nvdiffrast GL plugin live
#    in the env, and torch's build does not add $CONDA_PREFIX/include on
#    its own when the env is not conda-activated.
B=/home/data/nvme1/sdfleap-bench
export CONDA_PREFIX=$B/miniforge3/envs/tnteval
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$B/miniforge3/envs/tnteval/bin:$PATH
export CPATH=$B/miniforge3/envs/tnteval/include:/usr/local/cuda/include
export LIBRARY_PATH=$B/miniforge3/envs/tnteval/lib
export LD_LIBRARY_PATH=$B/miniforge3/envs/tnteval/lib
export TORCH_CUDA_ARCH_LIST=8.9
PY=$B/miniforge3/envs/tnteval/bin/python
cd $B/SDFleap
S=$(date +%s)
$PY scripts/eval_tnt/run_eval.py --mesh out/tnt/Barn/mesh_gof.ply --scene Barn --gt_root data/tnt --out_dir $B/eval/barn-sdfleap > $B/logs/barn-evalA2.log 2>&1
echo "EVALA2_RC=$? wall=$(( $(date +%s) - S ))s" >> $B/logs/barn-evalA2.log
S=$(date +%s)
$PY scripts/eval_tnt/run_eval.py --mesh $B/sideb/out-barn/geometry/mesh_gof.ply --scene Barn --gt_root data/tnt --out_dir $B/eval/barn-splat2world > $B/logs/barn-evalB2.log 2>&1
echo "EVALB2_RC=$? wall=$(( $(date +%s) - S ))s" >> $B/logs/barn-evalB2.log
echo BOTH_EVALS_DONE
