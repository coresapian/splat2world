#!/bin/bash
# Barn Side A: SDFleap with configs/tnt.json. Claim created by operator.
export NVCC_PREPEND_FLAGS=${NVCC_PREPEND_FLAGS:-}
B=/home/data/nvme1/sdfleap-bench
export HF_HOME=$B/hf-home
export HF_HUB_DISABLE_XET=1
cd $B/SDFleap
source $B/miniforge3/etc/profile.d/conda.sh
conda activate sdfleap
bash $B/harness/vram_poll.sh $B/logs/vram-barn-sideA.log >/dev/null 2>&1 &
P=$!
trap 'kill $P 2>/dev/null' EXIT INT TERM
T0=$(date +%s)
echo "=== BARN SIDE A SDFleap $(date -Is) ==="
python scripts/reconstruct.py --scan data/tnt/Barn --config configs/tnt.json --out out/tnt/Barn > $B/logs/barn-sideA.log 2>&1
RC=$?
WALL=$(( $(date +%s) - T0 ))
echo "barn sideA rc=$RC wall=${WALL}s" | tee -a $B/logs/barn-sideA.log
kill $P 2>/dev/null
awk '{if($2>m)m=$2} END{print "barn sideA peak VRAM MiB: " m+0}' $B/logs/vram-barn-sideA.log | tee $B/logs/barn-peaks.txt
echo "=== BARN SIDE A DONE $(date -Is) ==="
