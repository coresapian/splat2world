"""Verification client for the WildTrack3D live GUI server.

Feeds frames from a REAL video file through the live websocket path exactly as the browser does
(JPEG frames at about 2 frames per second after a start message carrying the prompt box), and checks
that annotated JPEG frames and per-frame table rows come back. No synthetic imagery: the frames come
from the given video file.

Usage:
    python test_live_client.py ws://127.0.0.1:7860/ws/live /path/to/clip.mp4 737,187,1175,1079 [n_frames]

Prints a JSON summary and exits non-zero if any expected annotated frame or row is missing.
"""
import asyncio
import os
import io
import json
import sys
import time

import av
import numpy as np
import websockets
from PIL import Image


def read_frames(path, fps, n):
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        step = max(1, round(float(stream.average_rate) / fps))
        for i, frame in enumerate(container.decode(video=0)):
            if i % step == 0:
                frames.append(frame.to_ndarray(format='rgb24'))
            if len(frames) >= n:
                break
    return frames


def to_jpeg(frame, quality=85):
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format='JPEG', quality=quality)
    return buf.getvalue()


async def main():
    url, video, box_s = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    box = [float(v) for v in box_s.split(',')]
    frames = read_frames(video, 2.0, n)
    print(f'feeding {len(frames)} real frames from {video}', flush=True)
    results, annotated, notes = [], [], []
    headers = {'X-WT3D-Token': os.environ['WT3D_TOKEN']} if os.environ.get('WT3D_TOKEN') else None
    async with websockets.connect(url, max_size=64 * 2**20, additional_headers=headers) as ws:
        async def receiver():
            while True:
                msg = await ws.recv()
                if isinstance(msg, bytes):
                    annotated.append(msg)
                else:
                    data = json.loads(msg)
                    if data.get('type') == 'result':
                        results.append(data)
                    elif data.get('type') in ('ready', 'started', 'stopped', 'error'):
                        notes.append(data)
                        if data.get('type') == 'stopped':
                            return
        recv_task = asyncio.create_task(receiver())
        await asyncio.sleep(0.5)
        await ws.send(json.dumps({'type': 'start', 'box': box, 'label': 'worker'}))
        t0 = time.time()
        for f in frames:
            await ws.send(to_jpeg(f))
            await asyncio.sleep(0.5)
        await ws.send(json.dumps({'type': 'stop'}))
        try:
            await asyncio.wait_for(recv_task, timeout=300)
        except asyncio.TimeoutError:
            recv_task.cancel()
        took = time.time() - t0
    ok = len(annotated) == len(frames) and len(results) == len(frames)
    scores = [r['row']['score'] for r in results if r['row'].get('score') is not None]
    summary = {
        'frames_sent': len(frames), 'annotated_back': len(annotated), 'rows_back': len(results),
        'score_min': min(scores) if scores else None, 'score_mean': (sum(scores) / len(scores)) if scores else None,
        'first_center': results[0]['row'].get('center') if results else None,
        'last_center': results[-1]['row'].get('center') if results else None,
        'wall_s': round(took, 1), 'notes': notes, 'ok': ok,
    }
    print(json.dumps(summary, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    asyncio.run(main())
