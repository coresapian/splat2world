#!/bin/bash
# Master harness: claim is created by the operator before this runs.
# Runs Side A then Side B, each with 1s VRAM polling, then eval on both.
set -u
B=/home/data/nvme1/sdfleap-bench
export HF_HOME=$B/hf-home
export HF_HUB_DISABLE_XET=1
cd $B/SDFleap
source $B/miniforge3/etc/profile.d/conda.sh

POLL_PIDS=()
start_poll() {
  rm -f "$B/logs/vram-$1.log"
  bash "$B/harness/vram_poll.sh" "$B/logs/vram-$1.log" >/dev/null 2>&1 &
  P=$!
  POLL_PIDS+=("$P")
}
cleanup_polls() { for p in "${POLL_PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; }
trap cleanup_polls EXIT INT TERM
peak() { awk '{if($2>m)m=$2} END{print m+0}' "$B/logs/vram-$1.log"; }

echo "=== SIDE A SDFleap $(date -Is) ==="
start_poll sideA; T0=$(date +%s)
conda activate sdfleap
python scripts/reconstruct.py --scan data/skoltech3d/scans/dragon --config configs/skoltech3d.json --out out/skoltech3d/dragon > $B/logs/sideA.log 2>&1
echo "sideA rc=$? wall=$(( $(date +%s) - T0 ))s" | tee -a $B/logs/sideA.log
conda deactivate; kill "$P" 2>/dev/null
echo "sideA peak VRAM MiB: $(peak sideA)" | tee $B/logs/peaks.txt

echo "=== SIDE B splat2world $(date -Is) ==="
start_poll sideB; T0=$(date +%s)
$B/miniforge3/envs/fgsbench/bin/python $B/harness/run_sideb.py > $B/logs/sideB.log 2>&1
echo "sideB rc=$? wall=$(( $(date +%s) - T0 ))s" | tee -a $B/logs/sideB.log
kill "$P" 2>/dev/null
echo "sideB peak VRAM MiB: $(peak sideB)" | tee -a $B/logs/peaks.txt

echo "=== EVAL $(date -Is) ==="
conda activate sdfleap
mkdir -p $B/eval/sdfleap $B/eval/splat2world $B/eval/s2w-as-sdfleap-tree/out
# Side B mesh placed where the eval pattern expects it is not needed:
# run_eval takes an explicit --mesh path per scene.
python scripts/eval_skoltech3d/run_eval.py --mesh $B/SDFleap/out/skoltech3d/dragon/mesh.ply --scene dragon --data_root data/skoltech3d --out_dir $B/eval/sdfleap > $B/logs/evalA.log 2>&1
echo "evalA rc=$?"
python scripts/eval_skoltech3d/run_eval.py --mesh $B/sideb/out/geometry/high_quality_mesh.ply --scene dragon --data_root data/skoltech3d --out_dir $B/eval/splat2world > $B/logs/evalB.log 2>&1
echo "evalB rc=$?"
echo "=== BENCH DONE $(date -Is) ==="
