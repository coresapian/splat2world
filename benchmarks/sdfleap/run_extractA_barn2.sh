#!/bin/bash
# Side A eval extract, rerun against the real laser ground truth
# (data/tnt/Barn/Barn.ply replaced 2026-12-15; see RESULT notes).
B=/home/data/nvme1/sdfleap-bench
LOG=$B/logs/barn-extractA2.log
VRAM=$B/logs/vram-barn-extractA2.log
rm -f $VRAM
bash $B/harness/vram_poll.sh $VRAM &
POLL=$!
trap 'kill $POLL 2>/dev/null' EXIT INT TERM
cd $B/SDFleap
S=$(date +%s)
HF_HOME=$B/hf-home HF_HUB_DISABLE_XET=1 $B/miniforge3/envs/sdfleap/bin/python scripts/eval_tnt/extract.py --run out/tnt/Barn --gt_root data/tnt > $LOG 2>&1
RC=$?
E=$(date +%s)
kill $POLL 2>/dev/null
echo "EXTRACTA2_RC=$RC wall=$((E-S))s" >> $LOG
echo "extractA2 peak VRAM MiB: $(awk '{print $2}' $VRAM | sort -n | tail -1)" >> $B/logs/barn-peaks.txt
ls -lh out/tnt/Barn/mesh_gof.ply >> $LOG
