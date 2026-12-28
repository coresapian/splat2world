#!/usr/bin/env bash
# Start the WildTrack3D live GUI server. See README.md in this folder.
#
# Every machine-specific value comes from the environment: copy
# run_live.env.example to run_live.env, fill in this machine's
# values, and source that file before running this script. Nothing
# machine-specific is written in this file.
#
# Log rotation: the server log grows without bound. Rotate it with
# logrotate using logrotate.example.conf in this folder (adjust the
# path there), or the platform equivalent.
set -euo pipefail

WT3D_HOME="${WT3D_HOME:?set WT3D_HOME first (see run_live.env.example)}"
WT="$WT3D_HOME/wildtrack3d-test"            # existing WildTrack3D test area: venv, checkpoint, source
APP="$WT3D_HOME/wildtrack3d-live/app"       # deployed copy of this folder
LOG="$WT3D_HOME/wildtrack3d-live/server.log"

# The model checkpoint only loads with the release environment switches set.
set -a
# shellcheck disable=SC1091
source "$WT/wildtrack3d/configs/final/wildtrack3d.env.sh"
set +a

export HF_HOME="$WT/hf-cache"                 # the machine default HF cache points at a locked archive path
export HF_HUB_DISABLE_XET=1
export WT3D_CKPT="$WT/ckpt/model.ckpt"
export WT3D_SRC="$WT/wildtrack3d"
export WT3D_RUNS="${WT3D_RUNS:-$WT3D_HOME/wildtrack3d-live/runs}"
export PYTHONUNBUFFERED=1

# TLS for the camera-safe HTTPS listener (browsers only allow camera
# access on secure pages). Preferred: a certificate issued for this
# host, supplied through WT3D_TLS_CERT and WT3D_TLS_KEY (for example
# a tailnet certificate from `tailscale cert`, or a local CA), which
# server.py picks up from the environment. Only when no certificate
# is configured does this script generate a self-signed one, using
# WT3D_TLS_NAME and WT3D_TLS_IPS for the names it covers.
TLS_DIR="$APP/tls"
if [ -n "${WT3D_TLS_CERT:-}" ] && [ -n "${WT3D_TLS_KEY:-}" ]; then
  echo "using configured TLS certificate: $WT3D_TLS_CERT"
elif [ ! -f "$TLS_DIR/cert.pem" ]; then
  mkdir -p "$TLS_DIR"
  SAN="DNS:${WT3D_TLS_NAME:-localhost},DNS:localhost,IP:127.0.0.1"
  if [ -n "${WT3D_TLS_IPS:-}" ]; then
    IFS=',' read -ra IPS <<< "$WT3D_TLS_IPS"
    for ip in "${IPS[@]}"; do
      SAN="$SAN,IP:$ip"
    done
  fi
  openssl req -x509 -newkey rsa:2048 -nodes -days 825 \
    -keyout "$TLS_DIR/key.pem" -out "$TLS_DIR/cert.pem" \
    -subj "/CN=${WT3D_TLS_NAME:-localhost}" \
    -addext "subjectAltName=$SAN" \
    2>/dev/null
  chmod 600 "$TLS_DIR/key.pem"
fi

cd "$APP"
exec "$WT/venv/bin/python" server.py --host "${WT3D_HOST:-127.0.0.1}" --port "${WT3D_PORT:-7860}" >>"$LOG" 2>&1
