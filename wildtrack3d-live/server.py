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
import io
import json
import logging
import os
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
        from wilddet3d.tracker import WildTrack3D
        say(f'loading model from {CKPT} ...')
        t0 = time.time()
        MODEL = WildTrack3D.from_checkpoint(CKPT)
        PROVENANCE = dict(getattr(MODEL, 'provenance', {}) or {})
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


def result_rows(results, labels, start_frame=0):
    rows = []
    for t, r in enumerate(results):
        n = len(r['score'])
        for i in range(n):
            row = {'frame': start_frame + t, 'object': i + 1, 'label': labels[i] if i < len(labels) else 'object',
                   'score': round(float(r['score'][i]), 4)}
            if r['center'] is not None and np.isfinite(r['center'][i]).all():
                row['center'] = [round(float(v), 3) for v in r['center'][i]]
                row['dims'] = [round(float(v), 3) for v in r['dims'][i]]
                row['rot'] = euler_deg(r['R'][i])
            rows.append(row)
    return rows


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def jpeg_bytes(frame_rgb, quality=88):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(frame_rgb).save(buf, format='JPEG', quality=quality)
    return buf.getvalue()


def decode_jpeg(data):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))


# ----------------------------------------------------------------------------------------------- app
from fastapi import FastAPI, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

app = FastAPI(title='WildTrack3D Live')


@app.on_event('startup')
def _startup():
    if getattr(_startup, '_done', False):
        return  # the TLS listener in the same process fires startup a second time
    _startup._done = True
    for name in ('uvicorn', 'uvicorn.access', 'uvicorn.error'):
        logging.getLogger(name).addHandler(_RingHandler())
    threading.Thread(target=load_model, daemon=True).start()
    say(f'server up; runs dir {RUNS}; chunk size {CHUNK_FRAMES} frames')


@app.get('/')
def index():
    return FileResponse(APP_DIR / 'index.html')


@app.get('/api/status')
def status():
    used, peak = gpu_mem_mib()
    return {
        'model_loaded': MODEL is not None,
        'model_error': MODEL_ERROR,
        'provenance': PROVENANCE,
        'gpu_mem_mib': used,
        'gpu_peak_mib': peak,
        'processing_fps': round(STATE['processing_fps'], 2),
        'frames_processed': STATE['frames_processed'],
        'busy': STATE['busy'],
        'chunk_state': STATE['chunk_state'],
        'chunk_frames': CHUNK_FRAMES,
        'live_sessions': STATE['live_sessions'],
        'log': list(LOG_LINES)[-40:],
    }


# ----------------------------------------------------------------------------------------------- uploads
CLIPS = {}
JOBS = {}


class DetectBody(BaseModel):
    text: str


class TrackBody(BaseModel):
    boxes: list
    labels: list = []


@app.post('/api/clips')
async def upload_clip(file: UploadFile):
    if MODEL is None:
        return JSONResponse({'error': 'model not loaded yet'}, status_code=503)
    from wilddet3d.tracker import read_video
    cid = uuid.uuid4().hex[:12]
    cdir = RUNS / f'clip-{cid}'
    (cdir / 'frames').mkdir(parents=True, exist_ok=True)
    raw = cdir / f'input{Path(file.filename or "clip.mp4").suffix or ".mp4"}'
    raw.write_bytes(await file.read())
    try:
        frames, out_fps = read_video(str(raw), UPLOAD_FPS, UPLOAD_MAX_FRAMES, return_fps=True)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({'error': f'could not decode video: {exc}'}, status_code=400)
    from PIL import Image
    for i, f in enumerate(frames):
        Image.fromarray(f).save(cdir / 'frames' / f'{i:04d}.jpg', quality=90)
    h, w = frames[0].shape[:2]
    CLIPS[cid] = {'dir': cdir, 'n': len(frames), 'fps': float(out_fps), 'w': w, 'h': h}
    say(f'clip {cid}: {len(frames)} frames at {out_fps:.1f} fps, {w}x{h}')
    return {'clip_id': cid, 'n_frames': len(frames), 'fps': float(out_fps), 'w': w, 'h': h}


def _clip_frames(clip):
    from PIL import Image
    return [np.asarray(Image.open(clip['dir'] / 'frames' / f'{i:04d}.jpg').convert('RGB'))
            for i in range(clip['n'])]


@app.get('/api/clips/{cid}/first.jpg')
def clip_first(cid: str):
    clip = CLIPS.get(cid)
    if not clip:
        return JSONResponse({'error': 'unknown clip'}, status_code=404)
    return FileResponse(clip['dir'] / 'frames' / '0000.jpg', media_type='image/jpeg')


@app.post('/api/clips/{cid}/detect')
def clip_detect(cid: str, body: DetectBody):
    if MODEL is None:
        return JSONResponse({'error': 'model not loaded yet'}, status_code=503)
    clip = CLIPS.get(cid)
    if not clip:
        return JSONResponse({'error': 'unknown clip'}, status_code=404)
    from wilddet3d.tracker import default_intrinsics
    frames = _clip_frames(clip)
    K = default_intrinsics(clip['h'], clip['w'])
    with MODEL_LOCK:
        det = MODEL.detect(frames[0], K, texts=[body.text], score_threshold=0.3)
    out = []
    boxes = np.asarray(det['boxes2d'])
    scores = np.asarray(det['scores'])
    for i in range(len(boxes)):
        item = {'box': [round(float(v), 1) for v in boxes[i]], 'score': round(float(scores[i]), 3)}
        if det.get('center') is not None:
            item['center'] = [round(float(v), 3) for v in np.asarray(det['center'])[i]]
            item['dims'] = [round(float(v), 3) for v in np.asarray(det['dims'])[i]]
        out.append(item)
    out.sort(key=lambda d: -d['score'])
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
    jid = uuid.uuid4().hex[:12]
    labels = [body.labels[i] if i < len(body.labels) and body.labels[i] else 'object'
              for i in range(len(body.boxes))]
    JOBS[jid] = {'state': 'running', 'progress': 0.0, 'message': 'starting'}
    threading.Thread(target=_run_track_job, args=(jid, cid, body.boxes, labels), daemon=True).start()
    return {'job_id': jid}


def _run_track_job(jid, cid, boxes, labels):
    from wilddet3d.tracker import default_intrinsics, draw_tracks, write_video
    clip = CLIPS[cid]
    job = JOBS[jid]
    try:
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
        out_dir = clip['dir']
        write_video(str(out_dir / 'tracked.mp4'), rendered, clip['fps'])
        rows = result_rows(results, labels)
        payload = {'model': PROVENANCE, 'K': K.tolist(), 'fps': clip['fps'],
                   'convention': 'OpenCV camera, metres; dims = W,H,L; rot = yaw,pitch,roll degrees (approx)',
                   'predictions': rows}
        (out_dir / 'predictions.json').write_text(json.dumps(payload, indent=1))
        job.update({'state': 'done', 'progress': 1.0, 'message': f'{len(frames)} frames in {took:.1f} s',
                    'rows': rows, 'took_s': round(took, 1)})
        say(f'clip {cid} track done: {len(frames)} frames in {took:.1f} s')
    except Exception as exc:  # noqa: BLE001
        job.update({'state': 'error', 'message': f'{type(exc).__name__}: {exc}'})
        say(f'clip {cid} track FAILED: {exc}')
    finally:
        STATE['busy'] = ''


@app.get('/api/jobs/{jid}')
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        return JSONResponse({'error': 'unknown job'}, status_code=404)
    return job


@app.get('/api/clips/{cid}/tracked.mp4')
def clip_tracked(cid: str):
    clip = CLIPS.get(cid)
    path = clip['dir'] / 'tracked.mp4' if clip else None
    if not path or not path.exists():
        return JSONResponse({'error': 'not tracked yet'}, status_code=404)
    return FileResponse(path, media_type='video/mp4')


@app.get('/api/clips/{cid}/predictions.json')
def clip_predictions(cid: str):
    clip = CLIPS.get(cid)
    path = clip['dir'] / 'predictions.json' if clip else None
    if not path or not path.exists():
        return JSONResponse({'error': 'not tracked yet'}, status_code=404)
    return FileResponse(path, media_type='application/json', filename=f'{cid}-predictions.json')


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
    jpegs = [jpeg_bytes(f) for f in rendered]
    rows = result_rows(results, labels)
    next_box = box
    last = results[-1]
    if last['masks'] is not None and len(last['masks']) > 0 and float(last['score'][0]) >= 0.3:
        nb = mask_box(np.asarray(last['masks'][0]))
        if nb is not None:
            next_box = nb
    return rows, jpegs, next_box, took


@app.websocket('/ws/live')
async def live_ws(ws: WebSocket):
    await ws.accept()
    if MODEL is None:
        await ws.send_json({'type': 'error', 'message': 'model not loaded yet'})
        await ws.close()
        return
    from wilddet3d.tracker import default_intrinsics
    sid = uuid.uuid4().hex[:12]
    sdir = RUNS / f'live-{sid}'
    (sdir / 'annotated').mkdir(parents=True, exist_ok=True)
    sess = {'box': None, 'K': None, 'labels': ['object'], 'buffer': [], 'next_frame': 0,
            'rows': [], 'started': False, 'chunks': 0}
    LIVE[sid] = sess
    STATE['live_sessions'] += 1
    say(f'live session {sid} connected')
    await ws.send_json({'type': 'ready', 'session': sid, 'chunk_frames': CHUNK_FRAMES,
                        'note': 'near-live chunked tracking: expect a few seconds of delay'})
    loop = asyncio.get_event_loop()

    async def flush_chunk(final=False):
        frames = [f for _, f in sess['buffer']]
        seqs = [s for s, _ in sess['buffer']]
        sess['buffer'] = []
        if not frames or sess['box'] is None:
            return
        STATE['chunk_state'] = f'session {sid}: tracking chunk of {len(frames)} frames'
        rows, jpegs, next_box, took = await loop.run_in_executor(
            None, _process_chunk, frames, sess['box'], sess['K'], sess['labels'])
        sess['box'] = next_box
        sess['chunks'] += 1
        for k, (seq, row, jpg) in enumerate(zip(seqs, [r for r in rows if r['object'] == 1], jpegs)):
            row = dict(row)
            row['frame'] = seq
            sess['rows'].append(row)
            (sdir / 'annotated' / f'{seq:05d}.jpg').write_bytes(jpg)
            await ws.send_json({'type': 'result', 'seq': seq, 'row': row,
                                'chunk_took_s': round(took, 2), 'final': final})
            await ws.send_bytes(jpg)
        STATE['chunk_state'] = f'session {sid}: chunk {sess["chunks"]} done in {took:.1f} s'
        say(f'live {sid} chunk {sess["chunks"]}: {len(frames)} frames in {took:.1f} s')

    try:
        while True:
            msg = await ws.receive()
            if msg['type'] == 'websocket.disconnect':
                break
            if msg.get('text'):
                data = json.loads(msg['text'])
                kind = data.get('type')
                if kind == 'detect':
                    frame = decode_jpeg(base64.b64decode(data['image_b64']))
                    h, w = frame.shape[:2]
                    sess['K'] = default_intrinsics(h, w)
                    with MODEL_LOCK:
                        det = MODEL.detect(frame, sess['K'], texts=[data.get('text', 'object')],
                                           score_threshold=0.3)
                    boxes = np.asarray(det['boxes2d'])
                    scores = np.asarray(det['scores'])
                    out = [{'box': [round(float(v), 1) for v in boxes[i]],
                            'score': round(float(scores[i]), 3)} for i in range(len(boxes))]
                    out.sort(key=lambda d: -d['score'])
                    await ws.send_json({'type': 'detect_result', 'detections': out})
                elif kind == 'start':
                    sess['box'] = [float(v) for v in data['box']]
                    if data.get('label'):
                        sess['labels'] = [data['label']]
                    sess['started'] = True
                    say(f'live {sid} started, box {sess["box"]}')
                    await ws.send_json({'type': 'started'})
                elif kind == 'stop':
                    await flush_chunk(final=True)
                    break
            elif msg.get('bytes'):
                if not sess['started'] or sess['box'] is None:
                    continue
                frame = decode_jpeg(msg['bytes'])
                if sess['K'] is None:
                    h, w = frame.shape[:2]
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
        STATE['live_sessions'] = max(0, STATE['live_sessions'] - 1)
        STATE['chunk_state'] = 'idle'
        _finish_live_session(sid, sess, sdir)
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
        (sdir / 'data.json').write_text(json.dumps(payload, indent=1))
        files = sorted((sdir / 'annotated').glob('*.jpg'))
        if files:
            from wilddet3d.tracker import write_video
            frames = [decode_jpeg(p.read_bytes()) for p in files]
            write_video(str(sdir / 'tracked.mp4'), frames, LIVE_FPS)
    except Exception as exc:  # noqa: BLE001
        say(f'live {sid} finish failed: {exc}')


@app.get('/api/live/{sid}/data.json')
def live_data(sid: str):
    path = RUNS / f'live-{sid}' / 'data.json'
    if not path.exists():
        return JSONResponse({'error': 'no such finished session'}, status_code=404)
    return FileResponse(path, media_type='application/json', filename=f'{sid}-data.json')


@app.get('/api/live/{sid}/tracked.mp4')
def live_video(sid: str):
    path = RUNS / f'live-{sid}' / 'tracked.mp4'
    if not path.exists():
        return JSONResponse({'error': 'no such finished session'}, status_code=404)
    return FileResponse(path, media_type='video/mp4')


@app.get('/healthz')
def healthz():
    return Response('ok', media_type='text/plain')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--tls-port', type=int, default=7861)
    parser.add_argument('--host', default='0.0.0.0')
    args = parser.parse_args()
    import uvicorn
    # Optional second listener with the self-signed certificate, same process and same model:
    # browsers only allow camera access on secure pages, and Tailscale Serve needs root on this
    # machine, so the app serves its own TLS on --tls-port when tls/cert.pem + tls/key.pem exist.
    cert = Path(os.environ.get('WT3D_TLS_CERT', str(APP_DIR / 'tls' / 'cert.pem')))
    key = Path(os.environ.get('WT3D_TLS_KEY', str(APP_DIR / 'tls' / 'key.pem')))
    if cert.exists() and key.exists():
        cfg = uvicorn.Config(app, host=args.host, port=args.tls_port, log_level='info',
                             ssl_certfile=str(cert), ssl_keyfile=str(key))
        threading.Thread(target=uvicorn.Server(cfg).run, daemon=True).start()
        say(f'TLS listener on port {args.tls_port} (self-signed certificate)')
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
