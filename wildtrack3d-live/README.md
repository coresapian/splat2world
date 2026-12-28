# WildTrack3D Live GUI

A real working web GUI for WildTrack3D, cloned from the upstream demo and rebuilt as a single-page
application with a small FastAPI server. It does two things:

- **Upload mode**: track a captured clip and inspect everything the model produced.
- **Live mode**: near-live chunked tracking from the camera in your own browser (phone or computer).

Licence note for the model and demo code: see the upstream WildTrack3D repository; the videos used in
testing are Pexels Licence, free to use.

## Origin

Cloned from the upstream demo app (`demo/wildtrack3d/app.py`, Gradio) in the WildTrack3D release tree
(upstream wildtrack3d, tested tree ed953105; the demo code is byte-identical to the vendored d4df756
tree). Kept from the demo: model loading (`WildTrack3D.from_checkpoint`), `model.track`, `model.detect`,
annotation rendering (`draw_tracks`), video writing (`write_video`), the top-view idea, and the
predictions JSON shape. Replaced: the whole Gradio shell, replaced by `server.py` (FastAPI) plus
`index.html` (one page, no build step), upload sessions, live chunked sessions over a websocket, the
status strip, the in-page server log, and per-session downloads.

## Start and stop (on the GPU workstation)

Start (the app takes port 7860; stop the upstream demo first if it is running):

```
tmux kill-session -t wildtrack3d-demo 2>/dev/null
tmux new-session -d -s wildtrack3d-live '<DATA_ROOT>/nvme1/wildtrack3d-live/app/run_live.sh'
```

Stop, one command, verified (process gone, port free, graphics card memory back to idle):

```
tmux kill-session -t wildtrack3d-live
```

Inside the page, the live mode **Stop session** button ends a camera session and releases the model
work; the server keeps running for the next session.

Addresses (no password; the page is only as private as these networks). **The primary test surface
is the GPU workstation desktop itself**: open http://localhost:7860 in a browser on the GPU workstation GNOME desktop.
Localhost counts as a secure page in browsers, so the camera works there with no certificate and no
firewall change. The other addresses are secondary:

- Home LAN: http://<GPU_WORKSTATION_LAN_ADDRESS>:7860
- Tailscale: http://<GPU_WORKSTATION_TAILSCALE_ADDRESS>:7860
- Camera-safe HTTPS (self-signed): https://<GPU_WORKSTATION_HOST>:7861 — for live mode from a
  phone or another computer. Browsers only allow camera access on secure pages (HTTPS or localhost);
  the plain http addresses above work for upload mode and for watching, but the camera will be
  blocked there. The preferred certificate is one issued for the host (a Tailscale certificate or a
  local CA), supplied through `WT3D_TLS_CERT` and `WT3D_TLS_KEY` in `run_live.env`; only when none is
  configured does `run_live.sh` generate a self-signed one on first start, and then the browser shows
  a certificate warning the first time: choose "Advanced" then "Proceed" (Chrome)
  or "Visit this website" (Safari) once, after which the camera prompt appears normally. The
  generated certificate covers the name and addresses configured in `run_live.env`. (Tailscale Serve would give a
  warning-free address but needs root on the GPU workstation:
  `sudo tailscale serve --bg --https=443 http://127.0.0.1:7860` — if that is ever run,
  https://<GPU_WORKSTATION_HOST> works with no warning and the self-signed listener is no
  longer needed.)
- Note: the LAN and Tailscale addresses also need ports 7860/7861 open in the GPU workstation's own host
  firewall (`/etc/nftables.conf`) and in the Proxmox firewall for the virtual machine; the Proxmox
  side was opened 2026-12-16, the host firewall side is a short sudo step recorded in the build
  report. Localhost on the desktop needs neither.

Server log file: `<DATA_ROOT>/nvme1/wildtrack3d-live/server.log`. Sessions and outputs are stored under
`<DATA_ROOT>/nvme1/wildtrack3d-live/runs/` (one folder per upload clip and per live session).

## What each panel does

- **Status strip** (always visible): model loaded or not, graphics card memory in use and its peak,
  measured processing speed in frames per second, total frames processed, what the server is busy with,
  and the current live chunk state. Under the panels, the server's recent log lines.
- **Upload mode**: pick or drop a clip. It is sampled at 2 frames per second (up to 120 frames) and the
  first frame appears on a canvas. Click two opposite corners to draw a prompt box (several boxes are
  allowed), or type a text prompt and press **Auto-detect** to have the model box the named object.
  **Track** runs the model over the whole clip; progress shows in the panel. When it finishes, the
  annotated video plays in the page (mask, 2D box, and the projected wireframe of the measured 3D
  box), the per-frame table fills, the top view draws the object paths, and the downloads are the
  tracked video, the per-frame data (JSON), a `tracks.json` in the same schema the splat2world
  pipeline writes (schema 2: rotation matrices, provenance with the checkpoint hash), and a
  colourised depth video.
- **Live mode**: press **Start camera** and allow the camera in your browser (this browser's camera is
  the feed; the server machine has no camera of its own). A **camera selector** next to the button
  lists every camera the browser can see (on the GPU workstation desktop that includes any USB camera passed
  through to the virtual machine, such as the XIAO boards); it defaults to the first camera, and
  picking another one restarts the feed on that camera. **Freeze frame and draw** captures a still:
  click two corners for the box, or auto-detect from a text prompt. **Start tracking** begins the frame pump
  (about 2 frames per second). The original and annotated views sit side by side; the annotated view,
  presence score, centre readout, top view and per-frame table update as each chunk comes back.
  Under the annotated view, a **depth panel** shows the model's depth map for the same frame,
  colourised per frame (near is red, far is blue, black is no reading). **Stop session** ends it
  and produces the session video and data downloads, including the session's own `tracks.json`
  in the pipeline schema. Each session folder also holds `session.jsonl`, one line per tracked
  chunk (frames, seconds, lowest presence score) plus a closing line with the frames the server
  received and the frames the browser says it dropped while the model was busy.
- **Top view**: object centres in the camera frame, x in metres to the right, z in metres forward, one
  coloured trail per object, camera marked at the origin. The latest position of each object also
  draws its **footprint**: a rectangle of the object's width and length, rotated by its heading,
  with a tick pointing to the front of the box.
- **Per-frame table**: frame number, object, presence score, centre x/y/z in metres, size
  (width x height x length) in metres, and rotation as approximate yaw/pitch/roll in degrees. The row
  for the frame currently playing (upload) or most recently returned (live) is highlighted. The JSON
  download carries the full rotation matrices.

## Honest timing

Live mode is **near-live chunked tracking, not real time**. Measured on this machine (RTX 4060 Ti)
with real 1080p construction footage fed through the live path: chunks of 8 frames took 4.6 to 5.3
seconds each (about 1.6 frames per second through the chunked path; the whole-clip path measures
1.7 to 1.8 frames per second). The annotated view therefore runs roughly one chunk behind the
camera: about 4 seconds of footage plus about 5 seconds of processing. Between chunks the prompt
box is carried forward from the previous chunk's last mask. Graphics memory: about 5,300 MiB with
the model loaded and idle, 7,418 MiB peak allocated during the chunked live test, and 9,535 MiB
peak resident measured for the same model in the earlier full test. Upload mode processes a full
clip at the same model speed (32 frames in 18.7 seconds on the test clip).

## Files

- `server.py` — the FastAPI server: model loading, upload sessions, tracking jobs, the live websocket,
  status and log endpoints, downloads.
- `index.html` — the whole page (layout, canvas box drawing, camera pump, top view, table).
- `run_live.sh` — the launcher used on the GPU workstation: sources the model's release environment file, points
  the Hugging Face cache at the fast drive, and starts the server on port 7860. Every machine-specific
  value (paths, bind address, certificate names) comes from `run_live.env`, copied from
  `run_live.env.example` and never committed. The server log is rotated with logrotate; see
  `logrotate.example.conf`.
- `test_live_client.py` — the verification client: feeds frames from a real video file through the
  live websocket path exactly as the browser does and checks that annotated frames and table rows
  come back.

Model weights stay on the GPU workstation only and are never committed to this repository.
