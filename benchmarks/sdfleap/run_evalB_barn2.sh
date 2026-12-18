#!/bin/bash
# Side B Barn eval only, rerun: the first attempt died at 13:41 when the
# tmux server exited mid-scan (socket /tmp/tmux-1000/default vanished; no
# error in the eval itself). Same command and environment as the Side A
# eval that completed (EVALA2_RC=0, wall 547 s).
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
$PY scripts/eval_tnt/run_eval.py --mesh $B/sideb/out-barn/geometry/mesh_gof.ply --scene Barn --gt_root data/tnt --out_dir $B/eval/barn-splat2world > $B/logs/barn-evalB2.log 2>&1
echo "EVALB2_RC=$? wall=$(( $(date +%s) - S ))s" >> $B/logs/barn-evalB2.log
echo EVALB_DONE
