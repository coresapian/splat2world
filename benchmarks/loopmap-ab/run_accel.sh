#!/bin/bash
# Accelerated LoopMap re-test driver, ai-gpu, 2026-12-16.
set -u
cd /home/data/nvme1/loopmap-ab
PY=/home/data/nvme1/loopmap-ab/env/bin/python
mkdir -p run-accel
LOG=run-accel/infer.log
echo "=== START $(date -Is) ===" | tee "$LOG"

# 1-second GPU polling, killed explicitly when inference finishes (avoids
# the race where pgrep exits immediately before Python starts)
(
  while true; do
    ts=$(date +%s.%N)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed "s/^/$ts,/" >> run-accel/peak_apps.csv
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed "s/^/$ts,/" >> run-accel/peak_gpu.csv
    sleep 1
  done
) &
POLLER=$!
trap 'kill $POLLER 2>/dev/null' EXIT INT TERM

HF_HOME=/home/data/nvme1/loopmap-ab/hf-home "$PY" run_loopmap_accel.py >> "$LOG" 2>&1
RC=$?
kill $POLLER 2>/dev/null; wait $POLLER 2>/dev/null
trap - EXIT INT TERM
echo "INFER_RC=$RC" | tee -a "$LOG"
if [ $RC -ne 0 ]; then echo "DRIVER_STOP_AFTER_INFER_FAILURE" | tee -a "$LOG"; exit $RC; fi

echo "=== COLMAP EXPORT $(date -Is) ===" | tee -a "$LOG"
/home/data/nvme1/loopmap-ab/env/bin/loopmap-export-colmap run-accel/scene.npz run-accel/colmap.zip >> "$LOG" 2>&1
echo "EXPORT_RC=$?" | tee -a "$LOG"
rm -rf run-accel/colmap-model
mkdir -p run-accel/colmap-model
( cd run-accel/colmap-model && unzip -o -q ../colmap.zip )
ls run-accel/colmap-model/sparse/0/ >> "$LOG" 2>&1

echo "=== POSE COMPARE vs COLMAP $(date -Is) ===" | tee -a "$LOG"
"$PY" pose_compare_accel.py >> "$LOG" 2>&1
echo "POSE_RC=$?" | tee -a "$LOG"

echo "=== POSE COMPARE accel vs old LoopMap $(date -Is) ===" | tee -a "$LOG"
"$PY" pose_compare_old_vs_new.py >> "$LOG" 2>&1
echo "POSE_OLD_RC=$?" | tee -a "$LOG"

echo "=== DONE $(date -Is) ===" | tee -a "$LOG"
echo "RUN_ACCEL_ALL_DONE" >> run-accel/driver.done
