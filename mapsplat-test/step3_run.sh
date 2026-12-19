#!/bin/bash
exec > >(tee -a /home/data/nvme1/mapsplat-test/logs/step3_driver.log) 2>&1
echo "MARKER run start $(date)"
export PATH=/home/data/nvme1/mapsplat-test/env/bin:$PATH
export HF_HOME=/home/data/nvme1/mapsplat-test/hf-cache
export TORCH_EXTENSIONS_DIR=/home/data/nvme1/mapsplat-test/torch-extensions
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader >> /home/data/nvme1/mapsplat-test/logs/gpu_mem_poll.log; sleep 2; done ) &
POLLER=$!
trap 'kill $POLLER 2>/dev/null' EXIT INT TERM
/usr/bin/time -v /home/data/nvme1/mapsplat-test/env/bin/python /home/data/nvme1/mapsplat-test/driver.py 2>&1
echo "driver exit code $?"
kill $POLLER
sort -n /home/data/nvme1/mapsplat-test/logs/gpu_mem_poll.log | tail -1
echo "MARKER run done $(date)"
