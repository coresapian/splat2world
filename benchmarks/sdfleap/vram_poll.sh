#!/bin/bash
# Poll GPU memory once per second until killed; $1 = output log
while true; do
  echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" >> "$1"
  sleep 1
done
