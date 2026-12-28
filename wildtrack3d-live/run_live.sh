#!/usr/bin/env bash
# Start the WildTrack3D live GUI server on ai-gpu. See README.md in this folder.
set -euo pipefail

WT=/home/data/nvme1/wildtrack3d-test          # existing WildTrack3d test area: venv, checkpoint, source
APP=/home/data/nvme1/wildtrack3d-live/app     # deployed copy of this folder
LOG=/home/data/nvme1/wildtrack3d-live/server.log

# The model checkpoint only loads with the release environment switches set.
set -a
# shellcheck disable=SC1091
source "$WT/wildtrack3d/configs/final/wildtrack3d.env.sh"
set +a

export HF_HOME="$WT/hf-cache"                 # the machine default HF cache points at a locked archive path
export HF_HUB_DISABLE_XET=1
export WT3D_CKPT="$WT/ckpt/model.ckpt"
export WT3D_SRC="$WT/wildtrack3d"
export WT3D_RUNS=/home/data/nvme1/wildtrack3d-live/runs
export PYTHONUNBUFFERED=1

# Self-signed TLS certificate for the camera-safe HTTPS listener on port 7861 (browsers only allow
# camera access on secure pages; Tailscale Serve would need root on this machine). Generated once.
TLS_DIR="$APP/tls"
if [ ! -f "$TLS_DIR/cert.pem" ]; then
  mkdir -p "$TLS_DIR"
  openssl req -x509 -newkey rsa:2048 -nodes -days 825 \
    -keyout "$TLS_DIR/key.pem" -out "$TLS_DIR/cert.pem" \
    -subj "/CN=ai-gpu-2.tail661a9e.ts.net" \
    -addext "subjectAltName=DNS:ai-gpu-2.tail661a9e.ts.net,DNS:localhost,IP:100.94.7.28,IP:192.168.0.155,IP:127.0.0.1" \
    2>/dev/null
  chmod 600 "$TLS_DIR/key.pem"
fi

cd "$APP"
exec "$WT/venv/bin/python" server.py --host 127.0.0.1 --port 7860 >>"$LOG" 2>&1
