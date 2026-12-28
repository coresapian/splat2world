"""Regression tests for the round 4 external audit residuals."""

import asyncio
import http.server
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


def _load_server_module():
    import importlib.util
    import os
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r4-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r4",
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


# ------------------------------------------------------------------- T1

def test_registration_holds_clip_until_released(tmp_path):
    """An in-progress upload: registration itself is the hold, so
    eviction cannot delete the clip mid-upload; after the creator
    releases, the clip becomes evictable."""
    server = _load_server_module()
    server.CLIPS.clear()
    server.JOBS.clear()
    old_cap = server.MAX_CLIPS
    server.MAX_CLIPS = 1
    try:
        d = tmp_path / "uploading"
        d.mkdir()
        assert server._register_clip("up", {"dir": d, "n": 0})
        assert server.CLIPS["up"]["uses"] == 1
        d2 = tmp_path / "other"
        d2.mkdir()
        assert server._register_clip("other", {"dir": d2, "n": 0}) is False
        assert (tmp_path / "uploading").exists()
        server._release_clip("up")  # upload finished
        assert server._register_clip("other", {"dir": d2, "n": 0})
        assert not (tmp_path / "uploading").exists()  # now evicted
        assert set(server.CLIPS) == {"other"}
    finally:
        server.MAX_CLIPS = old_cap
        server.CLIPS.clear()
        server.JOBS.clear()


def test_download_holds_clip_for_response_lifetime(tmp_path):
    """An in-progress download: the response holds the clip until
    its background release runs, and eviction waits for it."""
    server = _load_server_module()
    server.CLIPS.clear()
    server.JOBS.clear()
    old_cap = server.MAX_CLIPS
    server.MAX_CLIPS = 1
    try:
        d = tmp_path / "clipdl"
        (d / "frames").mkdir(parents=True)
        (d / "frames" / "0000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        assert server._register_clip("dl", {"dir": d, "n": 1})
        server._release_clip("dl")  # its upload finished earlier
        response = server.clip_first("dl")
        assert server.CLIPS["dl"]["uses"] == 1  # held by the response
        d2 = tmp_path / "other"
        d2.mkdir()
        assert server._register_clip("other", {"dir": d2, "n": 0}) is False
        assert (tmp_path / "clipdl").exists()

        # Send the response end to end; its release runs as the send
        # completes (round 5 shape: exactly-once release in the
        # response call itself, not a background task).
        scope = {"type": "http", "method": "GET", "http_version": "1.1",
                 "scheme": "http", "path": "/x", "query_string": b"",
                 "headers": [], "server": ("test", 80), "client": ("test", 1)}
        calls = {"n": 0}

        async def receive():
            calls["n"] += 1
            if calls["n"] == 1:
                return {"type": "http.request", "body": b"", "more_body": False}
            await asyncio.sleep(3600)
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        asyncio.run(response(scope, receive, send))
        assert server.CLIPS["dl"]["uses"] == 0
        assert server._register_clip("other", {"dir": d2, "n": 0})
        assert not (tmp_path / "clipdl").exists()  # evictable again
    finally:
        server.MAX_CLIPS = old_cap
        server.CLIPS.clear()
        server.JOBS.clear()


def test_download_unknown_clip_is_404_without_hold():
    server = _load_server_module()
    server.CLIPS.clear()
    response = server.clip_first("nope")
    assert response.status_code == 404
    assert server.CLIPS == {}


# ------------------------------------------------------------------- T2

def test_fetch_slow_drip_hits_total_deadline(monkeypatch):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", "100000")
                self.end_headers()
                for _ in range(100):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.2)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        ar, "_resolve_global_addresses",
        lambda host, deadline=None: [ar.ipaddress.ip_address("127.0.0.1")],
    )
    monkeypatch.setattr(ar, "_TOTAL_FETCH_SECONDS", 1.0)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            ar._http_get(f"http://example.com:{port}/drip")
    finally:
        server.shutdown()
    elapsed = time.monotonic() - started
    # The per-read deadline fired near the 1 second budget, long
    # before the drip could deliver its 100 KB (about 20 seconds).
    assert elapsed < 5
