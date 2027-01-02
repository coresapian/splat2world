"""Regression tests for the round 5 external audit residuals."""

import asyncio
import http.server
import io
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


def _load_server_module():
    import importlib.util
    import os
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r5-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r5",
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


# ------------------------------------------------------------------- U1

def test_upload_endpoint_end_to_end(tmp_path, monkeypatch):
    """The real upload endpoint, with only the video decoder and the
    image writer stubbed: before the round 5 fix this returned 400
    for every upload because read_video was out of scope in the
    worker function."""
    import numpy as np

    server = _load_server_module()
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server, "MODEL", object())
    server.CLIPS.clear()
    server.JOBS.clear()

    tracker = types.ModuleType("wilddet3d.tracker")

    def fake_read_video(path, fps, max_frames, return_fps=False):
        frames = [np.zeros((8, 12, 3), dtype=np.uint8) for _ in range(3)]
        return (frames, 10.0) if return_fps else frames

    tracker.read_video = fake_read_video
    wilddet = types.ModuleType("wilddet3d")
    wilddet.tracker = tracker
    monkeypatch.setitem(sys.modules, "wilddet3d", wilddet)
    monkeypatch.setitem(sys.modules, "wilddet3d.tracker", tracker)

    pil = types.ModuleType("PIL")
    pil_image = types.ModuleType("PIL.Image")

    class FakeImage:
        def save(self, path, quality=None):
            Path(path).write_bytes(b"\xff\xd8\xff\xd9")

    pil_image.fromarray = lambda arr: FakeImage()
    pil.Image = pil_image
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", pil_image)

    from fastapi.testclient import TestClient

    client = TestClient(server.app, raise_server_exceptions=False)
    response = client.post(
        "/api/clips",
        files={"file": ("clip.mp4", io.BytesIO(b"fake video bytes"), "video/mp4")},
        headers={"host": "127.0.0.1:7860"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["n_frames"] == 3
    cid = payload["clip_id"]
    assert cid in server.CLIPS
    assert server.CLIPS[cid]["n"] == 3
    # The upload's registration hold was released when it finished.
    assert server.CLIPS[cid]["uses"] == 0
    assert (tmp_path / f"clip-{cid}" / "frames" / "0000.png").exists()


# ------------------------------------------------------------------- U2

def _run_response(response):
    scope = {
        "type": "http", "method": "GET", "http_version": "1.1",
        "scheme": "http", "path": "/x", "query_string": b"",
        "headers": [], "server": ("test", 80), "client": ("test", 1),
    }
    sent = []
    calls = {"n": 0}

    async def receive():
        calls["n"] += 1
        if calls["n"] == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        # Block like a real connection with nothing to say; an
        # instantly-returning receive makes the disconnect listener
        # spin. The task group cancels this when the response ends.
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    return asyncio.run(response(scope, receive, send)), sent


def test_download_release_on_missing_file(tmp_path):
    server = _load_server_module()
    server.CLIPS.clear()
    d = tmp_path / "gone"
    (d / "frames").mkdir(parents=True)  # no 0000.png inside
    assert server._register_clip("gone", {"dir": d, "n": 1})
    server._release_clip("gone")
    # Round 7 minor: clip_first checks for the frame up front and
    # answers 404 (releasing the hold) instead of returning a file
    # response whose send fails with a 500. The held response's
    # finally-release on send errors remains as the second line of
    # defence for the other download paths.
    response = server.clip_first("gone")
    assert response.status_code == 404
    assert server.CLIPS["gone"]["uses"] == 0  # hold released


def test_download_release_exactly_once(tmp_path):
    server = _load_server_module()
    server.CLIPS.clear()
    d = tmp_path / "ok"
    (d / "frames").mkdir(parents=True)
    (d / "frames" / "0000.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert server._register_clip("ok", {"dir": d, "n": 1})
    server._release_clip("ok")
    response = server.clip_first("ok")
    _result, sent = _run_response(response)
    assert any(m["type"] == "http.response.body" for m in sent)
    assert server.CLIPS["ok"]["uses"] == 0
    # A second exit path firing must not eat a later hold.
    server._acquire_clip("ok")
    assert server.CLIPS["ok"]["uses"] == 1
    response._release_once()
    assert server.CLIPS["ok"]["uses"] == 1


# ------------------------------------------------------------------- U3

def test_fetch_header_drip_hits_deadline(monkeypatch):
    import socket as _socket

    listener = _socket.socket()
    listener.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        try:
            conn, _ = listener.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n")
                # Drip the remaining headers a byte at a time.
                for byte in b"Content-Length: 2\r\n\r\nok":
                    try:
                        conn.sendall(bytes([byte]))
                    except OSError:
                        return
                    time.sleep(0.2)
                time.sleep(2)
        except OSError:
            pass

    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setattr(
        ar, "_resolve_global_addresses",
        lambda host, deadline=None: [ar.ipaddress.ip_address("127.0.0.1")],
    )
    monkeypatch.setattr(ar, "_TOTAL_FETCH_SECONDS", 1.0)
    started = time.monotonic()
    try:
        with pytest.raises((TimeoutError, OSError)):
            ar._http_get(f"http://example.com:{port}/drip")
    finally:
        listener.close()
    assert time.monotonic() - started < 5


def test_resolve_global_addresses_deadline(monkeypatch):
    import socket as _socket

    def slow_getaddrinfo(*args, **kwargs):
        time.sleep(3)
        return _socket.getaddrinfo("127.0.0.1", None, proto=_socket.IPPROTO_TCP)

    monkeypatch.setattr(ar.socket, "getaddrinfo", slow_getaddrinfo)
    deadline = time.monotonic() + 0.5
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        ar._resolve_global_addresses("example.com", deadline=deadline)
    assert time.monotonic() - started < 2.5
