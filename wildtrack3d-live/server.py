"""WildTrack3D live GUI server: upload-a-clip tracking plus near-live chunked tracking from a browser camera.

Cloned from the upstream demo (demo/wildtrack3d/app.py in the WildTrack3D release tree) and rebuilt as a
single-page FastAPI application. The model side is unchanged: WildTrack3D.from_checkpoint, model.track,
model.detect, draw_tracks and write_video from wilddet3d.tracker. Everything around it (upload sessions,
live chunked sessions over a websocket, status, logs, downloads) is new.

Environment (set by run_live.sh):
    WT3D_CKPT  path to model.ckpt
    WT3D_SRC   path to the WildTrack3D source checkout (contains wilddet3d/)
    WT3D_RUNS  run/session storage directory (default: <this folder>/runs)

Live mode honesty: the model measures about 1.8 frames per second at 1080p on an RTX 4060 Ti, so live
mode is NOT real time. The browser sends frames at about 2 frames per second; the server tracks them in
chunks (CHUNK_FRAMES at a time), carries the prompt box forward from the previous chunk's last mask, and
streams the annotated frames back a few seconds behind the camera.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import io
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent
CKPT = os.environ.get('WT3D_CKPT', '')
SRC = os.environ.get('WT3D_SRC', '')
RUNS = Path(os.environ.get('WT3D_RUNS', str(APP_DIR / 'runs')))
RUNS.mkdir(parents=True, exist_ok=True)
if SRC:
    sys.path.insert(0, SRC)

CHUNK_FRAMES = int(os.environ.get('WT3D_CHUNK_FRAMES', '8'))
UPLOAD_FPS = 2.0
UPLOAD_MAX_FRAMES = 120
LIVE_FPS = 2.0
MAX_UPLOAD_BYTES = int(os.environ.get('WT3D_MAX_UPLOAD_MB', '512')) * 1024 * 1024
# Audit hardening: authentication token, session caps and retention.
# Set WT3D_TOKEN to require it; a non-loopback bind refuses to start
# without one (see main()).
AUTH_TOKEN = os.environ.get('WT3D_TOKEN', '')
MAX_CLIPS = int(os.environ.get('WT3D_MAX_CLIPS', '8'))
MAX_JOBS = int(os.environ.get('WT3D_MAX_JOBS', '16'))
MAX_LIVE_SESSIONS = int(os.environ.get('WT3D_MAX_LIVE_SESSIONS', '2'))
MAX_BOXES = int(os.environ.get('WT3D_MAX_BOXES', '16'))
RETENTION_SECONDS = float(os.environ.get('WT3D_RETENTION_HOURS', '24')) * 3600
_RATE_WINDOW = 60.0
_RATE_MAX = int(os.environ.get('WT3D_RATE_MAX_PER_MIN', '60'))
_RATE_HITS: dict = {}
# Host allowlist: a request is served only when its Host header (and
# any Origin header) names one of these hosts. This is a fixed
# allowlist, not a comparison against the request's own Host header,
# so a DNS-rebinding name never qualifies. Extend it for a named
# deployment with WT3D_ALLOWED_HOSTS (comma separated).
ALLOWED_HOSTS = {
    h.strip().lower()
    for h in os.environ.get(
        'WT3D_ALLOWED_HOSTS', '127.0.0.1,localhost,::1').split(',')
    if h.strip()
}
MAX_WS_TEXT_BYTES = int(os.environ.get('WT3D_MAX_WS_TEXT_KB', '64')) * 1024
MAX_WS_FRAME_BYTES = int(os.environ.get('WT3D_MAX_WS_FRAME_MB', '8')) * 1024 * 1024
# Whole-message cap: a base64 image of MAX_WS_FRAME_BYTES plus the
# JSON envelope. Enforced on the raw message before any parsing.
MAX_WS_MESSAGE_BYTES = MAX_WS_FRAME_BYTES * 2 + 65536


def _ws_text_error(text):
    """Size policy for one raw text message, applied to the whole
    message before parsing. Returns an error string or None."""
    size = len(text.encode('utf-8'))
    if size > MAX_WS_MESSAGE_BYTES:
        return 'message too large'
    if size > MAX_WS_TEXT_BYTES and '"image_b64"' not in text:
        return 'message too large'
    return None

MAX_FRAME_PIXELS = int(os.environ.get('WT3D_MAX_FRAME_PIXELS', '20000000'))
MAX_SESSION_FRAMES = int(os.environ.get('WT3D_MAX_SESSION_FRAMES', '3600'))
MAX_DETECT_TEXT = 200
_CAP_LOCK = threading.Lock()


def _host_allowed(value):
    if not value:
        return False
    host = value.strip().lower()
    if host.startswith('['):
        host = host[1:].split(']')[0]
    else:
        host = host.rsplit(':', 1)[0] if host.count(':') == 1 else host
    return host in ALLOWED_HOSTS


def _origin_allowed(origin):
    if not origin:
        return True
    from urllib.parse import urlparse
    return _host_allowed(urlparse(origin).netloc or urlparse(origin).hostname or '')


def _clip_has_running_job(cid):
    return any(
        job.get('cid') == cid and job.get('state') == 'running'
        for job in JOBS.values())


def _register_clip(cid, entry):
    """Insert a clip under the cap lock, evicting the oldest clips
    that are not in use (and their stored data) to make room.

    A clip is in use while a request or a job holds it through
    _acquire_clip, or while a job for it is still running; such
    clips are never evicted. Returns False when every stored clip
    is in use, so the caller can refuse the new clip instead.
    """
    import shutil
    evicted = []
    with _CAP_LOCK:
        # The creator holds the clip from the moment it exists, so
        # an in-progress upload can never be evicted from under
        # itself; the creator releases the hold when it finishes.
        entry['uses'] = 1
        while len(CLIPS) >= MAX_CLIPS:
            evictable = [
                key for key, value in CLIPS.items()
                if value.get('uses', 0) == 0 and not _clip_has_running_job(key)
            ]
            if not evictable:
                return False
            evicted.append(CLIPS.pop(evictable[0]))
        CLIPS[cid] = entry
    # File removal happens after the lock is released: deleting a
    # clip tree can take real time, and holding the registry lock
    # through it would stall every clip and job operation behind
    # the deletion.
    for old in evicted:
        shutil.rmtree(old['dir'], ignore_errors=True)
    return True


def _remove_clip(cid):
    """Remove a clip and its stored data. The registry removal
    happens under the cap lock; the file removal follows."""
    import shutil
    with _CAP_LOCK:
        entry = CLIPS.pop(cid, None)
    if entry is not None:
        shutil.rmtree(entry['dir'], ignore_errors=True)


def _acquire_clip(cid):
    """Hold a clip against eviction while it is being read or
    processed. Returns the clip entry, or None when it is gone."""
    with _CAP_LOCK:
        clip = CLIPS.get(cid)
        if clip is None:
            return None
        clip['uses'] = clip.get('uses', 0) + 1
        return clip


def _release_clip(cid):
    with _CAP_LOCK:
        clip = CLIPS.get(cid)
        if clip is not None:
            clip['uses'] = max(0, clip.get('uses', 0) - 1)


def _register_job(jid, entry):
    """Insert a job under the cap lock, evicting finished jobs
    first. Returns False when every stored job is still running."""
    with _CAP_LOCK:
        while len(JOBS) >= MAX_JOBS:
            finished = [k for k, v in JOBS.items() if v.get('state') in ('done', 'error')]
            if not finished:
                return False
            JOBS.pop(finished[0])
        JOBS[jid] = entry
        return True


def _rate_ok(key: str) -> bool:
    now = time.time()
    hits = [h for h in _RATE_HITS.get(key, []) if now - h < _RATE_WINDOW]
    if len(hits) >= _RATE_MAX:
        _RATE_HITS[key] = hits
        return False
    hits.append(now)
    _RATE_HITS[key] = hits
    return True


def _cleanup_runs() -> None:
    """Remove expired stored data this server owns.

    Only clip- and live- session directories are candidates, active
    clips and live sessions are never removed, and nothing else in
    the runs directory is touched.
    """
    cutoff = time.time() - RETENTION_SECONDS
    owned_active = set()
    with _CAP_LOCK:
        owned_active.update(str(v['dir']) for v in CLIPS.values())
        owned_active.update(str(RUNS / f'live-{sid}') for sid in LIVE)
    try:
        children = list(RUNS.iterdir())
    except OSError:
        return
    for child in children:
        try:
            if not child.is_dir():
                continue
            if not (child.name.startswith('clip-') or child.name.startswith('live-')):
                continue
            if str(child) in owned_active:
                continue
            if child.stat().st_mtime < cutoff:
                import shutil
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass


def _retention_loop() -> None:
    while True:
        time.sleep(3600)
        _cleanup_runs()


def _evict_oldest(store: dict, cap: int) -> None:
    while len(store) >= cap:
        store.pop(next(iter(store)), None)

# Session ids are server-generated hex, but the download routes take
# the id from the URL: anything outside this shape is rejected
# before it can reach a filesystem path or a download filename.
_SESSION_ID = re.compile(r'^[A-Za-z0-9_-]{1,64}$')


def _live_session_dir(sid: str):
    if not sid or not _SESSION_ID.match(sid):
        return None
    return RUNS / f'live-{sid}'

# ----------------------------------------------------------------------------------------------- logging
LOG_LINES: deque = deque(maxlen=200)


class _RingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = record.getMessage()
            if 'GET /api/status' in msg or 'GET /healthz' in msg:
                return  # the page polls status every second; keep it out of the visible log
            LOG_LINES.append(f'{time.strftime("%H:%M:%S")} {msg}')
        except Exception:
            pass


log = logging.getLogger('wt3d-live')
log.setLevel(logging.INFO)
log.addHandler(_RingHandler())
log.addHandler(logging.StreamHandler(sys.stdout))


def say(msg):
    log.info(msg)


# ----------------------------------------------------------------------------------------------- model
MODEL = None
PROVENANCE = {}
MODEL_LOCK = threading.Lock()
MODEL_ERROR = ''

STATE = {
    'frames_processed': 0,
    'processing_fps': 0.0,
    'busy': '',
    'chunk_state': 'idle',
    'live_sessions': 0,
}


def load_model():
    global MODEL, PROVENANCE, MODEL_ERROR
    try:
        expected = os.environ.get('WT3D_CHECKPOINT_SHA256', '').strip().lower()
        if expected:
            import hashlib
            digest = hashlib.sha256()
            with open(CKPT, 'rb') as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                # A computed-but-never-compared hash is decoration:
                # a mismatch refuses the load before the checkpoint
                # is handed to the model code.
                raise RuntimeError(
                    'checkpoint SHA-256 does not match WT3D_CHECKPOINT_SHA256; refusing to load')
        from wilddet3d.tracker import WildTrack3D
        say(f'loading model from {CKPT} ...')
        t0 = time.time()
        MODEL = WildTrack3D.from_checkpoint(CKPT)
        PROVENANCE = dict(getattr(MODEL, 'provenance', {}) or {})
        import hashlib
        digest = hashlib.sha256()
        with open(CKPT, 'rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        PROVENANCE['checkpoint_sha256'] = digest.hexdigest()
        say(f'model loaded in {time.time() - t0:.1f} s: {PROVENANCE}')
    except Exception as exc:  # noqa: BLE001
        MODEL_ERROR = f'{type(exc).__name__}: {exc}'
        say(f'MODEL LOAD FAILED: {MODEL_ERROR}')


def gpu_mem_mib():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(0) / 2**20), round(torch.cuda.max_memory_allocated(0) / 2**20)
    except Exception:
        pass
    return 0, 0


def _note_fps(n_frames, seconds):
    if seconds > 0:
        fps = n_frames / seconds
        STATE['processing_fps'] = fps if STATE['processing_fps'] == 0 else 0.5 * STATE['processing_fps'] + 0.5 * fps


def euler_deg(R):
    """Yaw, pitch, roll in degrees from a 3x3 rotation matrix (ZYX convention, approximate reading)."""
    R = np.asarray(R, dtype=np.float64)
    pitch = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return [round(float(yaw), 1), round(float(pitch), 1), round(float(roll), 1)]


# ----------------------------------------------------------------------------------- 3D box display
BOX_EDGES = [
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
]
OBJECT_COLOURS = [
    (255, 99, 71), (80, 200, 120), (90, 140, 255), (255, 190, 60),
    (200, 110, 255), (80, 210, 220), (255, 120, 180), (160, 220, 90),
]


def box_corners_cam(center, dims, R):
    """The eight corners of a tracked box in camera space.

    Corner index = (x>0) + 2*(y>0) + 4*(z>0), matching BOX_EDGES.
    dims are (width, height, length) along the object's own axes.
    """
    c = np.asarray(center, dtype=np.float64)
    d = np.abs(np.asarray(dims, dtype=np.float64))
    rot = np.asarray(R, dtype=np.float64)
    signs = np.array([[sx, sy, sz] for sz in (-0.5, 0.5) for sy in (-0.5, 0.5) for sx in (-0.5, 0.5)])
    corners = c + (rot @ (signs * d).T).T
    ordered = np.zeros_like(corners)
    for i, (sx, sy, sz) in enumerate(signs):
        j = (1 if sx > 0 else 0) + 2 * (1 if sy > 0 else 0) + 4 * (1 if sz > 0 else 0)
        ordered[j] = corners[i]
    return ordered


def overlay_wireframes(frame_rgb, result, K):
    """Draw the projected 3D wireframe boxes over an annotated frame (item 13).

    The upstream draw_tracks output (2D boxes and labels) stays; this
    adds the measured 3D box itself: its eight corners projected
    through the camera intrinsics, edges joined, in a per-object
    colour. An edge is skipped when either end sits behind the camera.
    """
    if result.get('center') is None or result.get('R') is None:
        return frame_rgb
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    for i in range(len(result['score'])):
        center, dims, R = result['center'][i], result['dims'][i], result['R'][i]
        if not (np.isfinite(center).all() and np.isfinite(dims).all() and np.isfinite(R).all()):
            continue
        corners = box_corners_cam(center, dims, R)
        colour = OBJECT_COLOURS[i % len(OBJECT_COLOURS)]
        pts = []
        for p in corners:
            if p[2] <= 0.05:
                pts.append(None)
            else:
                pts.append((fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy))
        for a, b in BOX_EDGES:
            if pts[a] is not None and pts[b] is not None:
                draw.line([pts[a], pts[b]], fill=colour, width=3)
        anchor = next((p for p in pts if p is not None), None)
        if anchor is not None:
            draw.ellipse([anchor[0] - 4, anchor[1] - 4, anchor[0] + 4, anchor[1] + 4], fill=colour)
    return np.asarray(img)


def colourise_depth(depth):
    """A depth map as an RGB image: near is red, far is blue, invalid black (item 15).

    Normalised per frame between the 2nd and 98th percentile of the
    finite depths, so the colours are comparable within a frame, not
    across frames; the annotated view carries the metric readout.
    """
    d = np.asarray(depth, dtype=np.float64)
    out = np.zeros((*d.shape, 3), dtype=np.uint8)
    finite = np.isfinite(d) & (d > 0)
    if finite.sum() < 10:
        return out
    lo, hi = np.percentile(d[finite], [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    t = np.zeros(d.shape, dtype=np.float64)
    t[finite] = np.clip((d[finite] - lo) / (hi - lo), 0, 1)  # 0 near, 1 far
    # Stops: red -> yellow -> green -> cyan -> blue as depth grows.
    stops_t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    stops_rgb = np.array([
        [255, 60, 40], [255, 210, 60], [70, 200, 90], [60, 180, 230], [40, 60, 220],
    ], dtype=np.float64)
    for ch in range(3):
        out[..., ch] = np.interp(t, stops_t, stops_rgb[:, ch]).astype(np.uint8)
    out[~finite] = 0
    return out


def heading_deg(R):
    """The box's forward heading in the camera's ground plane, degrees.

    The object's own length axis (its local z) seen from above:
    atan2 of its x and z components in camera space. The top view
    rotates each footprint by this angle.
    """
    R = np.asarray(R, dtype=np.float64)
    return round(float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))), 1)


def result_rows(results, labels, start_frame=0):
    rows = []
    for t, r in enumerate(results):
        n = len(r['score'])
        for i in range(n):
            score = float(r['score'][i])
            row = {'frame': start_frame + t, 'object': i + 1, 'label': labels[i] if i < len(labels) else 'object',
                   'score': round(score, 4) if np.isfinite(score) else None}
            if (r.get('center') is not None and i < len(r['center'])
                    and np.isfinite(r['center'][i]).all()):
                row['center'] = [round(float(v), 3) for v in r['center'][i]]
                if (r.get('dims') is not None and i < len(r['dims'])
                        and np.isfinite(r['dims'][i]).all()):
                    row['dims'] = [round(float(v), 3) for v in r['dims'][i]]
                if (r.get('R') is not None and i < len(r['R'])
                        and np.isfinite(r['R'][i]).all()):
                    row['rot'] = euler_deg(r['R'][i])
                    row['heading'] = heading_deg(r['R'][i])
            if r.get('masks') is not None and i < len(r['masks']):
                row['mask_px'] = int(np.asarray(r['masks'][i]).sum())
            rows.append(row)
    return rows


def frame_record(result, i, frame_index, image_name):
    """One tracks.json frame record from one model result (item 12)."""
    def vec(values):
        if values is None:
            return None
        arr = np.asarray(values, dtype=float)
        return arr.tolist() if np.isfinite(arr).all() else None

    score = float(result['score'][i])
    rotation = vec(np.asarray(result['R'][i])) if result.get('R') is not None else None
    return {
        'frame_index': frame_index,
        'image': image_name,
        'score': score if np.isfinite(score) else None,
        'center_m': vec(result['center'][i]) if result.get('center') is not None else None,
        'dims_m': vec(result['dims'][i]) if result.get('dims') is not None else None,
        'rotation': np.asarray(result['R'][i], dtype=float).tolist() if rotation is not None else None,
        'yaw_pitch_roll_deg': euler_deg(result['R'][i]) if rotation is not None else None,
        'mask_px': int(np.asarray(result['masks'][i]).sum())
        if result.get('masks') is not None and i < len(result['masks']) else None,
    }


def build_tracks_payload(results, labels, boxes, K, fps, source):
    """A tracks.json in the pipeline's schema 2 shape (item 12).

    Same object/frame structure the splat2world adapter writes, so
    one set of tools (the adapter's analyse and export-boxes among
    them) reads GUI runs and pipeline runs alike. Values that are
    missing or non-finite become null; the payload is dumped with
    allow_nan=False by the callers.
    """
    def vec(values):
        if values is None:
            return None
        arr = np.asarray(values, dtype=float)
        return arr.tolist() if np.isfinite(arr).all() else None

    objects = []
    n_objects = len(boxes)
    for i in range(n_objects):
        frames_out = []
        for t, r in enumerate(results):
            if i >= len(r['score']):
                continue
            frames_out.append(frame_record(r, i, t, f'{t:04d}.jpg'))
        first = results[0] if results else None
        objects.append({
            'index': i,
            'prompt_box': {
                'box_xyxy': [float(v) for v in boxes[i]],
                'score': (
                    float(first['score'][i])
                    if first is not None and i < len(first['score']) and np.isfinite(float(first['score'][i]))
                    else None
                ),
                'prompt': labels[i] if i < len(labels) else 'object',
                'center_m': vec(first['center'][i]) if first is not None and first.get('center') is not None else None,
                'dims_m': vec(first['dims'][i]) if first is not None and first.get('dims') is not None else None,
            },
            'start_frame': 0,
            'frames': frames_out,
        })
    return {
        'schema_version': 2,
        'provenance': {
            'checkpoint': _checkpoint_label(),
            'checkpoint_sha256': PROVENANCE.get('checkpoint_sha256'),
            'intrinsics': {
                'source': 'default_intrinsics',
                'fx': float(K[0, 0]), 'fy': float(K[1, 1]),
                'cx': float(K[0, 2]), 'cy': float(K[1, 2]),
            },
            'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'source': source,
            'rotation_convention': 'rotation is the object rotation in camera space; yaw_pitch_roll_deg is the ZYX reading',
            'dims_order': 'width, height, length (metres)',
        },
        'n_frames': len(results),
        'fps': fps,
        'prompts': labels,
        'n_objects': n_objects,
        'objects': objects,
    }


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def jpeg_bytes(frame_rgb, quality=88):
    # Distribution copy only: live stream frames for the browser.
    # Saved frames are lossless PNG (see _decode_and_save); the
    # original upload is preserved beside them. Never use this
    # lossy encode as a saved master or judging frame.
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(frame_rgb).save(buf, format='JPEG', quality=quality)
    return buf.getvalue()


def decode_jpeg(data, max_pixels=None):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        # Image.open reads only the header: the pixel count is known
        # (and refused) before the expensive full decode below.
        if max_pixels is not None and im.size[0] * im.size[1] > max_pixels:
            raise ValueError('image has too many pixels')
        return np.asarray(im.convert('RGB'))


def _valid_box(raw_box):
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        vals = [float(v) for v in raw_box]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(vals)):
        return None
    return vals


# ----------------------------------------------------------------------------------------------- app
from fastapi import FastAPI, Request, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

_SUBPROTOCOL_SAFE = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "!#$%&'*+-.^_`|~")


def _token_travels_in_subprotocol(token: str) -> bool:
    """Whether a token can travel in a WebSocket subprotocol value.

    A subprotocol is an HTTP token: ASCII letters and digits and a
    fixed punctuation set. (str.isalnum is Unicode-aware and would
    wave through non-ASCII letters a subprotocol cannot carry.)
    """
    return bool(token) and all(ch in _SUBPROTOCOL_SAFE for ch in token)


def _tokens_match(supplied: str, expected: str) -> bool:
    """Constant-time token comparison on UTF-8 bytes: comparing
    str values with hmac.compare_digest raises TypeError on
    non-ASCII input, which would surface as a 500 instead of a
    401."""
    return hmac.compare_digest(supplied.encode('utf-8'), expected.encode('utf-8'))


app = FastAPI(title='WildTrack3D Live')


@app.middleware('http')
async def _auth_and_origin(request, call_next):
    # Origin check: a browser request from another site is rejected;
    # requests with no Origin header (local tools) pass this check.
    if not _host_allowed(request.headers.get('host', '')):
        return JSONResponse({'error': 'host not allowed'}, status_code=403)
    if not _origin_allowed(request.headers.get('origin')):
        return JSONResponse({'error': 'origin not allowed'}, status_code=403)
    # The page itself is public: it carries no data, and its script
    # can only obtain the token after the page has loaded (it reads
    # the token from browser storage and presents it on every API
    # call and on the live socket). Gating the page behind the token
    # would lock a cold browser out for good. Every API path and the
    # WebSocket stay gated below.
    if request.method in ('GET', 'HEAD') and request.url.path == '/':
        return await call_next(request)
    if AUTH_TOKEN:
        supplied = request.headers.get('authorization', '')
        token = supplied[7:] if supplied.startswith('Bearer ') else request.headers.get('x-wt3d-token', '')
        if not _tokens_match(token, AUTH_TOKEN):
            # The status path also accepts its own token: the status
            # handler compares the presented credential against
            # WT3D_STATUS_TOKEN to decide the detailed view, so this
            # path must let that credential through, or the detailed
            # view could never be served when the two tokens differ.
            status_token = os.environ.get('WT3D_STATUS_TOKEN', '')
            if not (request.url.path == '/api/status' and status_token
                    and _tokens_match(token, status_token)):
                return JSONResponse({'error': 'authentication required'}, status_code=401)
    client = request.client.host if request.client else 'unknown'
    if request.method in ('POST', 'PUT', 'PATCH') and not _rate_ok(client):
        return JSONResponse({'error': 'rate limit exceeded'}, status_code=429)
    return await call_next(request)


@app.on_event('startup')
def _startup():
    if getattr(_startup, '_done', False):
        return  # the TLS listener in the same process fires startup a second time
    _startup._done = True
    for name in ('uvicorn', 'uvicorn.access', 'uvicorn.error'):
        logging.getLogger(name).addHandler(_RingHandler())
    threading.Thread(target=load_model, daemon=True).start()
    _cleanup_runs()
    threading.Thread(target=_retention_loop, daemon=True).start()
    say(f'server up; runs dir {RUNS}; chunk size {CHUNK_FRAMES} frames')


@app.get('/')
def index():
    return FileResponse(APP_DIR / 'index.html')


def _checkpoint_label() -> str:
    """The checkpoint's file name only: full paths are local
    bookkeeping and never leave the server in a response or a
    written payload."""
    return Path(CKPT).name if CKPT else ''


def _public_provenance() -> dict:
    return {
        'checkpoint': _checkpoint_label(),
        'checkpoint_sha256': PROVENANCE.get('checkpoint_sha256'),
    }


@app.get('/api/status')
def status(request: Request):
    used, peak = gpu_mem_mib()
    result = {
        'model_loaded': MODEL is not None,
        'model_error': 'model failed to load' if MODEL_ERROR else None,
        'gpu_mem_mib': used,
        'gpu_peak_mib': peak,
        'processing_fps': round(STATE['processing_fps'], 2),
        'frames_processed': STATE['frames_processed'],
        'busy': STATE['busy'],
        'chunk_state': STATE['chunk_state'],
        'chunk_frames': CHUNK_FRAMES,
        'live_sessions': STATE['live_sessions'],
    }
    # The detailed view (full error text, provenance, recent log
    # lines) can carry local paths and exception detail, so it is
    # gated: it is served only to a caller presenting
    # WT3D_STATUS_TOKEN, and only when that token is configured.
    token = os.environ.get('WT3D_STATUS_TOKEN', '')
    supplied = request.headers.get('x-wt3d-token', '')
    auth = request.headers.get('authorization', '')
    if auth.startswith('Bearer '):
        supplied = auth[7:]
    if token and supplied and _tokens_match(supplied, token):
        result['model_error_detail'] = MODEL_ERROR
        result['provenance'] = _public_provenance()
        result['log'] = list(LOG_LINES)[-40:]
    return result


# ----------------------------------------------------------------------------------------------- uploads
CLIPS = {}
JOBS = {}


class DetectBody(BaseModel):
    text: str

    def __init__(self, **data):
        super().__init__(**data)
        if len(self.text) > 200:
            raise ValueError('text is too long')


class TrackBody(BaseModel):
    boxes: list
    labels: list = []


@app.post('/api/clips')
async def upload_clip(file: UploadFile):
    if MODEL is None:
        return JSONResponse({'error': 'model not loaded yet'}, status_code=503)
    cid = uuid.uuid4().hex[:12]
    cdir = RUNS / f'clip-{cid}'
    if not _register_clip(cid, {'dir': cdir, 'n': 0, 'fps': 0.0, 'w': 0, 'h': 0}):
        return JSONResponse({'error': 'too many stored clips; try again later'}, status_code=429)
    try:
        return await _upload_clip_work(file, cid, cdir)
    except BaseException:
        # BaseException, not Exception: a cancelled upload
        # (client disconnect, server shutdown) raises
        # CancelledError, which is a BaseException and would
        # otherwise bypass the cleanup below.
        # The worker removes the clip on the failures it handles;
        # anything it does not (the decoder import failing, the
        # directory not being creatable, a stream error outside its
        # guards, a cancellation) must not leave a registered clip
        # and a partial directory behind either.
        _remove_clip(cid)
        raise
    finally:
        _release_clip(cid)


async def _upload_clip_work(file: UploadFile, cid: str, cdir):
    from wilddet3d.tracker import read_video
    (cdir / 'frames').mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or 'clip.mp4').suffix
    if not re.fullmatch(r'\.[A-Za-z0-9]{1,8}', suffix):
        suffix = '.mp4'
    raw = cdir / f'input{suffix}'
    # Stream the upload in chunks under a size cap: buffering the
    # whole file in memory first let one request exhaust the server.
    size = 0
    too_large = False
    with raw.open('wb') as handle:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                too_large = True
                break
            handle.write(chunk)
    if too_large:
        _remove_clip(cid)
        return JSONResponse(
            {'error': f'upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit'},
            status_code=413)
    def _decode_and_save():
        frames_local, out_fps_local = read_video(str(raw), UPLOAD_FPS, UPLOAD_MAX_FRAMES, return_fps=True)
        if not frames_local:
            return frames_local, out_fps_local
        from PIL import Image
        for i, f in enumerate(frames_local):
            Image.fromarray(f).save(cdir / 'frames' / f'{i:04d}.png')  # lossless master frame
        return frames_local, out_fps_local
    try:
        frames, out_fps = await asyncio.to_thread(_decode_and_save)
    except Exception as exc:  # noqa: BLE001
        _remove_clip(cid)
        say(f'upload decode failed: {exc}')
        return JSONResponse({'error': 'could not decode video'}, status_code=400)
    if not frames:
        _remove_clip(cid)
        return JSONResponse({'error': 'video contained no frames'}, status_code=400)
    h, w = frames[0].shape[:2]
    CLIPS[cid].update({'n': len(frames), 'fps': float(out_fps), 'w': w, 'h': h})
    say(f'clip {cid}: {len(frames)} frames at {out_fps:.1f} fps, {w}x{h}')
    return {'clip_id': cid, 'n_frames': len(frames), 'fps': float(out_fps), 'w': w, 'h': h}


def _clip_frames(clip):
    from PIL import Image
    out = []
    for i in range(clip['n']):
        with Image.open(clip['dir'] / 'frames' / f'{i:04d}.png') as im:
            out.append(np.asarray(im.convert('RGB')))
    return out


class _HeldFileResponse(FileResponse):
    """A FileResponse that releases its clip hold exactly once.

    The release runs in a finally block around the send itself, so
    it fires on a completed download, on a client disconnect, on a
    send error, and when the file turns out to be missing at send
    time. A background task alone covered only the clean path: a
    disconnect or a missing file leaked the hold and pinned the
    clip against eviction. The guard makes the release exactly
    once even if more than one exit path fires.
    """

    def __init__(self, *args, release=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._release_callback = release
        self._released = False

    def _release_once(self):
        if not self._released:
            self._released = True
            if self._release_callback is not None:
                self._release_callback()

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release_once()


@app.get('/api/clips/{cid}/first.png')
@app.get('/api/clips/{cid}/first.jpg')  # legacy route, serves lossless PNG
def clip_first(cid: str):
    clip = _acquire_clip(cid)
    if clip is None:
        return JSONResponse({'error': 'unknown clip'}, status_code=404)
    path = clip['dir'] / 'frames' / '0000.png'
    if not path.exists():
        _release_clip(cid)
        return JSONResponse({'error': 'no first frame'}, status_code=404)
    return _HeldFileResponse(path, media_type='image/png',
                             release=lambda: _release_clip(cid))


@app.post('/api/clips/{cid}/detect')
def clip_detect(cid: str, body: DetectBody):
    if MODEL is None:
        return JSONResponse({'error': 'model not loaded yet'}, status_code=503)
    clip = _acquire_clip(cid)
    if clip is None:
        return JSONResponse({'error': 'unknown clip'}, status_code=404)
    try:
        return _clip_detect_work(cid, clip, body)
    finally:
        _release_clip(cid)


def _clip_detect_work(cid: str, clip, body: DetectBody):
    from wilddet3d.tracker import default_intrinsics
    frames = _clip_frames(clip)
    K = default_intrinsics(clip['h'], clip['w'])
    with MODEL_LOCK:
        det = MODEL.detect(frames[0], K, texts=[body.text], score_threshold=0.3)
    out = []
    boxes = np.asarray(det['boxes2d'])
    scores = np.asarray(det['scores'])
    for i in range(len(boxes)):
        det_score = float(scores[i])
        item = {'box': [round(float(v), 1) for v in boxes[i]],
                'score': round(det_score, 3) if np.isfinite(det_score) else None}
        if det.get('center') is not None:
            c_arr = np.asarray(det['center'])[i]
            if np.isfinite(c_arr).all():
                item['center'] = [round(float(v), 3) for v in c_arr]
        if det.get('dims') is not None:
            d_arr = np.asarray(det['dims'])[i]
            if np.isfinite(d_arr).all():
                item['dims'] = [round(float(v), 3) for v in d_arr]
        out.append(item)
    out.sort(key=lambda d: -(d['score'] if d['score'] is not None else -1.0))
    say(f'clip {cid} detect "{body.text}": {len(out)} box(es)')
    return {'detections': out}


@app.post('/api/clips/{cid}/track')
def clip_track(cid: str, body: TrackBody):
    if MODEL is None:
        return JSONResponse({'error': 'model not loaded yet'}, status_code=503)
    clip = CLIPS.get(cid)
    if not clip:
        return JSONResponse({'error': 'unknown clip'}, status_code=404)
    if not body.boxes:
        return JSONResponse({'error': 'no prompt boxes'}, status_code=400)
    clean_boxes = []
    for raw_box in body.boxes:
        box = _valid_box(raw_box)
        if box is None:
            return JSONResponse({'error': 'each prompt box must be 4 finite numbers'}, status_code=400)
        clean_boxes.append(box)
    if len(clean_boxes) > MAX_BOXES:
        return JSONResponse({'error': 'too many prompt boxes'}, status_code=400)
    jid = uuid.uuid4().hex[:12]
    labels = [body.labels[i] if i < len(body.labels) and body.labels[i] else 'object'
              for i in range(len(clean_boxes))]
    if _acquire_clip(cid) is None:
        return JSONResponse({'error': 'unknown clip'}, status_code=404)
    if not _register_job(jid, {'state': 'running', 'progress': 0.0, 'message': 'starting', 'cid': cid}):
        _release_clip(cid)
        return JSONResponse({'error': 'too many jobs; try again later'}, status_code=429)
    try:
        threading.Thread(target=_run_track_job, args=(jid, cid, clean_boxes, labels), daemon=True).start()
    except Exception as exc:  # noqa: BLE001
        JOBS[jid].update({'state': 'error', 'message': 'could not start job'})
        _release_clip(cid)
        return JSONResponse({'error': 'could not start job'}, status_code=500)
    return {'job_id': jid}


def _run_track_job(jid, cid, boxes, labels):
    job = JOBS.get(jid)
    try:
        clip = CLIPS.get(cid)
        if clip is None:
            raise RuntimeError('clip no longer exists')
        from wilddet3d.tracker import default_intrinsics, draw_tracks, write_video
        STATE['busy'] = f'upload track job {jid}'
        frames = _clip_frames(clip)
        K = default_intrinsics(clip['h'], clip['w'])

        def progress(frac, desc=''):
            job['progress'] = round(float(frac), 3)
            job['message'] = desc or 'tracking'

        with MODEL_LOCK:
            t0 = time.time()
            results = MODEL.track(frames, boxes, K, progress=progress, fps=clip['fps'])
            took = time.time() - t0
        _note_fps(len(frames), took)
        STATE['frames_processed'] += len(frames)
        rendered = draw_tracks(frames, results, K, labels)
        rendered = [overlay_wireframes(f, r, K) for f, r in zip(rendered, results)]
        out_dir = clip['dir']
        write_video(str(out_dir / 'tracked.mp4'), rendered, clip['fps'])
        depth_frames = [colourise_depth(r['depth']) for r in results if r.get('depth') is not None]
        if len(depth_frames) == len(results):
            write_video(str(out_dir / 'depth.mp4'), depth_frames, clip['fps'])
        rows = result_rows(results, labels)
        payload = {'model': PROVENANCE, 'K': K.tolist(), 'fps': clip['fps'],
                   'convention': 'OpenCV camera, metres; dims = W,H,L; rot = yaw,pitch,roll degrees (approx)',
                   'predictions': rows}
        (out_dir / 'predictions.json').write_text(json.dumps(payload, indent=1, allow_nan=False))
        tracks_payload = build_tracks_payload(results, labels, boxes, K, clip['fps'],
                                              'wildtrack3d-live upload')
        (out_dir / 'tracks.json').write_text(json.dumps(tracks_payload, indent=2, allow_nan=False))
        job.update({'state': 'done', 'progress': 1.0, 'message': f'{len(frames)} frames in {took:.1f} s',
                    'rows': rows, 'took_s': round(took, 1)})
        say(f'clip {cid} track done: {len(frames)} frames in {took:.1f} s')
    except Exception as exc:  # noqa: BLE001
        if job is not None:
            job.update({'state': 'error', 'message': 'tracking failed'})
        say(f'clip {cid} track FAILED: {exc}')
    finally:
        STATE['busy'] = ''
        _release_clip(cid)


@app.get('/api/jobs/{jid}')
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        return JSONResponse({'error': 'unknown job'}, status_code=404)
    return job


@app.get('/api/clips/{cid}/tracked.mp4')
def clip_tracked(cid: str):
    clip = _acquire_clip(cid)
    path = clip['dir'] / 'tracked.mp4' if clip else None
    if not path or not path.exists():
        if clip is not None:
            _release_clip(cid)
        return JSONResponse({'error': 'not tracked yet'}, status_code=404)
    return _HeldFileResponse(path, media_type='video/mp4',
                             release=lambda: _release_clip(cid))


@app.get('/api/clips/{cid}/tracks.json')
def clip_tracks(cid: str):
    clip = _acquire_clip(cid)
    path = clip['dir'] / 'tracks.json' if clip else None
    if not path or not path.exists():
        if clip is not None:
            _release_clip(cid)
        return JSONResponse({'error': 'not tracked yet'}, status_code=404)
    return _HeldFileResponse(path, media_type='application/json', filename=f'{cid}-tracks.json',
                             release=lambda: _release_clip(cid))


@app.get('/api/clips/{cid}/depth.mp4')
def clip_depth(cid: str):
    clip = _acquire_clip(cid)
    path = clip['dir'] / 'depth.mp4' if clip else None
    if not path or not path.exists():
        if clip is not None:
            _release_clip(cid)
        return JSONResponse({'error': 'no depth video'}, status_code=404)
    return _HeldFileResponse(path, media_type='video/mp4',
                             release=lambda: _release_clip(cid))


@app.get('/api/clips/{cid}/predictions.json')
def clip_predictions(cid: str):
    clip = _acquire_clip(cid)
    path = clip['dir'] / 'predictions.json' if clip else None
    if not path or not path.exists():
        if clip is not None:
            _release_clip(cid)
        return JSONResponse({'error': 'not tracked yet'}, status_code=404)
    return _HeldFileResponse(path, media_type='application/json', filename=f'{cid}-predictions.json',
                             release=lambda: _release_clip(cid))


# ----------------------------------------------------------------------------------------------- live
LIVE = {}


def _process_chunk(frames, box, K, labels):
    """Track one chunk; returns (rows, annotated_jpegs, next_box). Runs in a worker thread."""
    from wilddet3d.tracker import draw_tracks
    with MODEL_LOCK:
        t0 = time.time()
        results = MODEL.track(frames, [box], K, fps=LIVE_FPS)
        took = time.time() - t0
    _note_fps(len(frames), took)
    STATE['frames_processed'] += len(frames)
    rendered = draw_tracks(frames, results, K, labels)
    rendered = [overlay_wireframes(f, r, K) for f, r in zip(rendered, results)]
    jpegs = [jpeg_bytes(f) for f in rendered]
    depth_jpegs = [
        jpeg_bytes(colourise_depth(r['depth'])) if r.get('depth') is not None else None
        for r in results
    ]
    per_frame_rows = []
    records = []
    label = labels[0] if labels else 'object'
    for t, r in enumerate(results):
        if r.get('score') is not None and len(r['score']) > 0:
            per_frame_rows.append(result_rows([r], labels, start_frame=t)[0])
            records.append(frame_record(r, 0, -1, ''))
        else:
            per_frame_rows.append({'frame': t, 'object': 1, 'label': label, 'score': None})
            records.append({
                'frame_index': -1, 'image': '', 'score': None,
                'center_m': None, 'dims_m': None, 'rotation': None,
                'yaw_pitch_roll_deg': None, 'mask_px': None,
            })
    rows = per_frame_rows
    next_box = box
    if not results:
        return rows, jpegs, depth_jpegs, records, next_box, took
    last = results[-1]
    if (last['masks'] is not None and len(last['masks']) > 0
            and len(last['score']) > 0
            and float(last['score'][0]) >= 0.3):
        nb = mask_box(np.asarray(last['masks'][0]))
        if nb is not None:
            next_box = nb
    return rows, jpegs, depth_jpegs, records, next_box, took


def _detect_frame(frame, K, text):
    """One detect call under the model lock; runs in a worker thread
    so the event loop stays free during GPU inference."""
    with MODEL_LOCK:
        return MODEL.detect(frame, K, texts=[text], score_threshold=0.3)


def _ws_token_ok(ws) -> bool:
    """WebSocket token check. A token in the query string leaks
    into server and proxy logs, so it is not accepted. Non-browser
    clients send the X-WT3D-Token header; browsers cannot set
    headers on a WebSocket, so they offer the token in the
    subprotocol list as ['wt3d-auth', token] and the server
    answers with the marker only, never the token."""
    if _tokens_match(ws.headers.get('x-wt3d-token', ''), AUTH_TOKEN):
        return True
    offered = [part.strip() for part in ws.headers.get('sec-websocket-protocol', '').split(',') if part.strip()]
    if 'wt3d-auth' not in offered:
        return False
    marker = offered.index('wt3d-auth')
    # The token is the entry immediately after the marker, not
    # just anywhere in the list.
    return marker + 1 < len(offered) and _tokens_match(offered[marker + 1], AUTH_TOKEN)


@app.websocket('/ws/live')
async def live_ws(ws: WebSocket):
    if AUTH_TOKEN and not _ws_token_ok(ws):
        await ws.close(code=4401)
        return
    if not _host_allowed(ws.headers.get('host', '')):
        await ws.close(code=4403)
        return
    if not _origin_allowed(ws.headers.get('origin')):
        await ws.close(code=4403)
        return
    _offered = [part.strip() for part in ws.headers.get('sec-websocket-protocol', '').split(',')]
    await ws.accept(subprotocol='wt3d-auth' if 'wt3d-auth' in _offered else None)
    if MODEL is None:
        await ws.send_json({'type': 'error', 'message': 'model not loaded yet'})
        await ws.close()
        return
    from wilddet3d.tracker import default_intrinsics
    sid = uuid.uuid4().hex[:12]
    sdir = RUNS / f'live-{sid}'
    (sdir / 'annotated').mkdir(parents=True, exist_ok=True)
    sess = {'box': None, 'K': None, 'labels': ['object'], 'buffer': [], 'next_frame': 0,
            'rows': [], 'started': False, 'chunks': 0, 'track_records': [],
            'client_stats': {}}
    chunk_log = None
    say(f'live session {sid} connected')
    loop = asyncio.get_running_loop()

    async def flush_chunk(final=False):
        frames = [f for _, f in sess['buffer']]
        seqs = [s for s, _ in sess['buffer']]
        sess['buffer'] = []
        if not frames or sess['box'] is None:
            return
        STATE['chunk_state'] = f'session {sid}: tracking chunk of {len(frames)} frames'
        rows, jpegs, depth_jpegs, records, next_box, took = await loop.run_in_executor(
            None, _process_chunk, frames, sess['box'], sess['K'], sess['labels'])
        sess['box'] = next_box
        sess['chunks'] += 1
        scores = [rec['score'] for rec in records if rec['score'] is not None]
        chunk_log.write(json.dumps({
            'chunk': sess['chunks'], 'frames': len(frames), 'seconds': round(took, 2),
            'min_score': min(scores) if scores else None,
            'first_seq': seqs[0] if seqs else None, 'last_seq': seqs[-1] if seqs else None,
        }, allow_nan=False) + '\n')
        chunk_log.flush()
        for k, (seq, row, jpg) in enumerate(zip(seqs, rows, jpegs)):
            row = dict(row)
            row['frame'] = seq
            sess['rows'].append(row)
            record = dict(records[k])
            record['frame_index'] = seq
            record['image'] = f'{seq:05d}.jpg'
            sess['track_records'].append(record)
            (sdir / 'annotated' / f'{seq:05d}.jpg').write_bytes(jpg)
            await ws.send_json({'type': 'result', 'seq': seq, 'row': row,
                                'chunk_took_s': round(took, 2), 'final': final})
            await ws.send_bytes(jpg)
            if depth_jpegs[k] is not None:
                await ws.send_json({'type': 'depth', 'seq': seq,
                                    'jpg_b64': base64.b64encode(depth_jpegs[k]).decode()})
        STATE['chunk_state'] = f'session {sid}: chunk {sess["chunks"]} done in {took:.1f} s'
        say(f'live {sid} chunk {sess["chunks"]}: {len(frames)} frames in {took:.1f} s')

    try:
        # Registration, the counter, and the ready send all live
        # inside the try: if the ready send fails, the finally block
        # still closes the chunk log, evicts the session, and returns
        # the counter instead of leaking all three.
        chunk_log = open(sdir / 'session.jsonl', 'a', encoding='utf-8')
        with _CAP_LOCK:
            if len(LIVE) >= MAX_LIVE_SESSIONS:
                chunk_log.close()
                import shutil
                shutil.rmtree(sdir, ignore_errors=True)
                await ws.send_json({'type': 'error', 'message': 'too many live sessions'})
                await ws.close()
                return
            LIVE[sid] = sess
            STATE['live_sessions'] = len(LIVE)
        await ws.send_json({'type': 'ready', 'session': sid, 'chunk_frames': CHUNK_FRAMES,
                            'note': 'near-live chunked tracking: expect a few seconds of delay'})
        while True:
            msg = await ws.receive()
            if msg['type'] == 'websocket.disconnect':
                break
            if msg.get('text'):
                _text_error = _ws_text_error(msg['text'])
                if _text_error:
                    await ws.send_json({'type': 'error', 'message': _text_error})
                    break
                data = json.loads(msg['text'])
                kind = data.get('type')
                if kind == 'detect':
                    if len(data.get('text', '')) > MAX_DETECT_TEXT:
                        await ws.send_json({'type': 'error', 'message': 'text is too long'})
                        continue
                    if len(data.get('image_b64', '')) > MAX_WS_FRAME_BYTES * 2:
                        await ws.send_json({'type': 'error', 'message': 'image too large'})
                        continue
                    try:
                        frame = decode_jpeg(base64.b64decode(data['image_b64']), max_pixels=MAX_FRAME_PIXELS)
                    except ValueError:
                        await ws.send_json({'type': 'error', 'message': 'image has too many pixels'})
                        continue
                    h, w = frame.shape[:2]
                    sess['K'] = default_intrinsics(h, w)
                    det = await loop.run_in_executor(
                        None, _detect_frame, frame, sess['K'],
                        data.get('text', 'object'))
                    boxes = np.asarray(det['boxes2d'])
                    scores = np.asarray(det['scores'])
                    out = []
                    for i in range(len(boxes)):
                        det_score = float(scores[i])
                        out.append({'box': [round(float(v), 1) for v in boxes[i]],
                                    'score': round(det_score, 3) if np.isfinite(det_score) else None})
                    out.sort(key=lambda d: -(d['score'] if d['score'] is not None else -1.0))
                    await ws.send_json({'type': 'detect_result', 'detections': out})
                elif kind == 'start':
                    box = _valid_box(data.get('box'))
                    if box is None:
                        await ws.send_json({'type': 'error', 'message': 'invalid prompt box'})
                        continue
                    sess['box'] = box
                    sess['initial_box'] = list(box)
                    if data.get('label'):
                        sess['labels'] = [str(data['label'])]
                    sess['started'] = True
                    say(f'live {sid} started, box {sess["box"]}')
                    await ws.send_json({'type': 'started'})
                elif kind == 'stop':
                    sess['client_stats'] = {
                        'frames_sent_by_client': data.get('frames_sent'),
                        'frames_dropped_by_client': data.get('frames_dropped'),
                    }
                    await flush_chunk(final=True)
                    break
            elif msg.get('bytes'):
                if len(msg['bytes']) > MAX_WS_FRAME_BYTES:
                    await ws.send_json({'type': 'error', 'message': 'frame too large'})
                    break
                if sess['next_frame'] >= MAX_SESSION_FRAMES:
                    await ws.send_json({'type': 'error', 'message': 'session frame limit reached'})
                    break
                if not sess['started'] or sess['box'] is None:
                    continue
                try:
                    frame = decode_jpeg(msg['bytes'], max_pixels=MAX_FRAME_PIXELS)
                except ValueError:
                    await ws.send_json({'type': 'error', 'message': 'frame has too many pixels'})
                    continue
                h, w = frame.shape[:2]
                if sess['K'] is None or sess.get('frame_hw') != (h, w):
                    if sess['buffer']:
                        await flush_chunk()
                    sess['frame_hw'] = (h, w)
                    sess['K'] = default_intrinsics(h, w)
                sess['buffer'].append((sess['next_frame'], frame))
                sess['next_frame'] += 1
                if len(sess['buffer']) >= CHUNK_FRAMES:
                    await flush_chunk()
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        say(f'live {sid} error: {exc}')
    finally:
        if chunk_log is not None:
            try:
                chunk_log.write(json.dumps({'session_end': True, 'frames_received': sess['next_frame'],
                                            'chunks': sess['chunks'], **sess['client_stats']},
                                           allow_nan=False) + '\n')
                chunk_log.close()
            except Exception:
                pass
        with _CAP_LOCK:
            LIVE.pop(sid, None)
            STATE['live_sessions'] = len(LIVE)
        STATE['chunk_state'] = 'idle'
        await loop.run_in_executor(None, _finish_live_session, sid, sess, sdir)
        say(f'live session {sid} ended: {sess["next_frame"]} frames, {sess["chunks"]} chunks')
        try:
            await ws.send_json({'type': 'stopped', 'session': sid, 'frames': sess['next_frame']})
        except Exception:
            pass


def _finish_live_session(sid, sess, sdir):
    """Assemble the session downloads: data.json and tracked.mp4 from the annotated frames."""
    try:
        payload = {'model': PROVENANCE, 'fps': LIVE_FPS,
                   'convention': 'OpenCV camera, metres; dims = W,H,L; rot = yaw,pitch,roll degrees (approx)',
                   'predictions': sess['rows']}
        (sdir / 'data.json').write_text(json.dumps(payload, indent=1, allow_nan=False))
        if sess.get('track_records'):
            first = sess['track_records'][0]
            tracks_payload = {
                'schema_version': 2,
                'provenance': {
                    'checkpoint': _checkpoint_label(),
                    'checkpoint_sha256': PROVENANCE.get('checkpoint_sha256'),
                    'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'source': 'wildtrack3d-live session',
                    'rotation_convention': 'rotation is the object rotation in camera space; yaw_pitch_roll_deg is the ZYX reading',
                    'dims_order': 'width, height, length (metres)',
                },
                'n_frames': len(sess['track_records']),
                'fps': LIVE_FPS,
                'prompts': sess['labels'],
                'n_objects': 1,
                'objects': [{
                    'index': 0,
                    'prompt_box': {
                        'box_xyxy': sess.get('initial_box'),
                        'score': first['score'],
                        'prompt': sess['labels'][0] if sess['labels'] else 'object',
                        'center_m': first['center_m'],
                        'dims_m': first['dims_m'],
                    },
                    'start_frame': sess['track_records'][0]['frame_index'],
                    'frames': sess['track_records'],
                }],
            }
            (sdir / 'tracks.json').write_text(json.dumps(tracks_payload, indent=2, allow_nan=False))
        files = sorted((sdir / 'annotated').glob('*.jpg'))
        if files:
            from wilddet3d.tracker import write_video
            frames = [decode_jpeg(p.read_bytes()) for p in files]
            write_video(str(sdir / 'tracked.mp4'), frames, LIVE_FPS)
    except Exception as exc:  # noqa: BLE001
        say(f'live {sid} finish failed: {exc}')


@app.get('/api/live/{sid}/tracks.json')
def live_tracks(sid: str):
    sdir = _live_session_dir(sid)
    path = sdir / 'tracks.json' if sdir else None
    if not path or not path.exists():
        return JSONResponse({'error': 'no such finished session'}, status_code=404)
    return FileResponse(path, media_type='application/json', filename=f'{sid}-tracks.json')


@app.get('/api/live/{sid}/data.json')
def live_data(sid: str):
    sdir = _live_session_dir(sid)
    path = sdir / 'data.json' if sdir else None
    if not path or not path.exists():
        return JSONResponse({'error': 'no such finished session'}, status_code=404)
    return FileResponse(path, media_type='application/json', filename=f'{sid}-data.json')


@app.get('/api/live/{sid}/tracked.mp4')
def live_video(sid: str):
    sdir = _live_session_dir(sid)
    path = sdir / 'tracked.mp4' if sdir else None
    if not path or not path.exists():
        return JSONResponse({'error': 'no such finished session'}, status_code=404)
    return FileResponse(path, media_type='video/mp4')


@app.get('/healthz')
def healthz():
    return Response('ok', media_type='text/plain')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--tls-port', type=int, default=7861)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not AUTH_TOKEN:
        parser.error('a non-loopback --host requires WT3D_TOKEN to be set')
    if AUTH_TOKEN and not _token_travels_in_subprotocol(AUTH_TOKEN):
        # A subprotocol value must be an HTTP token: a WT3D_TOKEN
        # outside that charset cannot travel in the browser's
        # subprotocol list, so browser live view could never
        # authenticate with it. Header clients are unaffected.
        say('warning: WT3D_TOKEN contains characters a WebSocket subprotocol cannot carry; '
            'browser live view will not be able to authenticate')
    import uvicorn
    # Optional second listener with the self-signed certificate, same process and same model:
    # browsers only allow camera access on secure pages, and Tailscale Serve needs root on this
    # machine, so the app serves its own TLS on --tls-port when tls/cert.pem + tls/key.pem exist.
    cert = Path(os.environ.get('WT3D_TLS_CERT', str(APP_DIR / 'tls' / 'cert.pem')))
    key = Path(os.environ.get('WT3D_TLS_KEY', str(APP_DIR / 'tls' / 'key.pem')))
    if cert.exists() and key.exists():
        cfg = uvicorn.Config(app, host=args.host, port=args.tls_port, log_level='info',
                             ws_max_size=MAX_WS_MESSAGE_BYTES,
                             ssl_certfile=str(cert), ssl_keyfile=str(key))
        threading.Thread(target=uvicorn.Server(cfg).run, daemon=True).start()
        say(f'TLS listener on port {args.tls_port} (self-signed certificate)')
    uvicorn.run(app, host=args.host, port=args.port, log_level='info', ws_max_size=MAX_WS_MESSAGE_BYTES)


if __name__ == '__main__':
    main()
