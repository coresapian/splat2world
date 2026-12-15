#!/bin/bash
# Retry the Tanks and Temples Barn laser ground-truth downloads until one
# succeeds. Google Drive is quota-blocking both files ("Too many users
# have viewed or downloaded this file recently", seen 2026-12-15 09:5x MST
# for the meta_train zip; the single-file GT id fails public-link
# retrieval). Attempt both every 10 minutes, log every attempt.
B=/home/data/nvme1/sdfleap-bench
PY=$B/miniforge3/envs/sdfleap/bin/python
D=$B/barn/gt-real
LOG=$B/logs/gt-retry.log
mkdir -p $D
for i in $(seq 1 40); do
  echo "=== attempt $i $(date -Is) ===" >> $LOG
  if [ ! -s $D/meta_train.zip ]; then
    $PY -m gdown 1jAr3IDvhVmmYeDWi0D_JfgiHcl70rzVE -O $D/meta_train.zip >> $LOG 2>&1
  fi
  if [ -s $D/meta_train.zip ] && unzip -l $D/meta_train.zip >/dev/null 2>&1; then
    echo "META_TRAIN_OK $(date -Is)" >> $LOG; break
  fi
  rm -f $D/meta_train.zip
  if [ ! -s $D/Barn-gt.zip ]; then
    $PY -m gdown 0B-ePgl6HF260UEVoYTVFX0V1MXM -O $D/Barn-gt.zip >> $LOG 2>&1
  fi
  if [ -s $D/Barn-gt.zip ] && unzip -l $D/Barn-gt.zip >/dev/null 2>&1; then
    echo "BARN_GT_OK $(date -Is)" >> $LOG; break
  fi
  rm -f $D/Barn-gt.zip
  sleep 600
done
echo "RETRY_LOOP_END $(date -Is)" >> $LOG
ls -lh $D >> $LOG
