"""Regression tests for the round 8 external audit residuals."""

import asyncio
import io
import os
import socket
import sys
import threading
import time
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


def _load_server_module():
    import importlib.util
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r8-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r8",
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


def _listener():
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]

    def accept_loop():
        try:
            conn, _ = sock.accept()
            conn.close()
        except OSError:
            pass

    threading.Thread(target=accept_loop, daemon=True).start()
    return sock, port


# ------------------------------------------------------- connect race

def test_pinned_http_connect_checks_deadline():
    listener, port = _listener()
    try:
        conn = ar._PinnedHTTPConnection(
            "example.com", port=port, timeout=5,
            pinned_ip="127.0.0.1", deadline=time.monotonic() - 1)
        with pytest.raises(TimeoutError):
            conn.connect()
    finally:
        listener.close()


def test_pinned_https_connect_checks_deadline():
    listener, port = _listener()
    try:
        conn = ar._PinnedHTTPSConnection(
            "example.com", port=port, timeout=5,
            pinned_ip="127.0.0.1", deadline=time.monotonic() - 1)
        with pytest.raises(TimeoutError):
            conn.connect()
    finally:
        listener.close()


def _stub_decoder(monkeypatch):
    import types

    tracker = types.ModuleType("wilddet3d.tracker")
    tracker.read_video = lambda *a, **k: ([], 0.0)
    wilddet = types.ModuleType("wilddet3d")
    wilddet.tracker = tracker
    monkeypatch.setitem(sys.modules, "wilddet3d", wilddet)
    monkeypatch.setitem(sys.modules, "wilddet3d.tracker", tracker)


# ------------------------------------------------------- upload cleanup

def test_upload_read_error_cleans_up(tmp_path, monkeypatch):
    """A stream error outside the worker's guards (deterministic,
    not dependent on the decoder package being absent) still
    removes the clip and its directory."""
    server = _load_server_module()
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server, "MODEL", object())
    server.CLIPS.clear()
    _stub_decoder(monkeypatch)

    class BadUpload:
        filename = "clip.mp4"

        async def read(self, n=-1):
            raise RuntimeError("stream broke")

    with pytest.raises(RuntimeError):
        asyncio.run(server.upload_clip(BadUpload()))
    assert server.CLIPS == {}
    assert list(tmp_path.glob("clip-*")) == []


def test_upload_cancellation_cleans_up(tmp_path, monkeypatch):
    """Cancelling an in-progress upload (client disconnect, server
    shutdown) raises CancelledError, a BaseException: the cleanup
    must run for it too."""
    server = _load_server_module()
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server, "MODEL", object())
    server.CLIPS.clear()
    _stub_decoder(monkeypatch)

    class SlowUpload:
        filename = "clip.mp4"

        async def read(self, n=-1):
            await asyncio.sleep(30)
            return b""

    async def run_and_cancel():
        task = asyncio.create_task(server.upload_clip(SlowUpload()))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel())
    assert server.CLIPS == {}
    assert list(tmp_path.glob("clip-*")) == []


# ------------------------------------------------------- LOW batch

def test_eviction_removes_files_outside_the_lock(tmp_path, monkeypatch):
    server = _load_server_module()
    server.CLIPS.clear()
    server.JOBS.clear()
    old_cap = server.MAX_CLIPS
    server.MAX_CLIPS = 1
    locked_during_rmtree = []
    real_rmtree = __import__("shutil").rmtree

    def spy_rmtree(path, ignore_errors=False):
        locked_during_rmtree.append(server._CAP_LOCK.locked())
        return real_rmtree(path, ignore_errors=ignore_errors)

    monkeypatch.setattr("shutil.rmtree", spy_rmtree)
    try:
        d = tmp_path / "old"
        d.mkdir()
        assert server._register_clip("old", {"dir": d, "n": 0})
        server._release_clip("old")
        d2 = tmp_path / "new"
        d2.mkdir()
        assert server._register_clip("new", {"dir": d2, "n": 0})
        assert locked_during_rmtree == [False]  # rmtree ran unlocked
        assert not d.exists()
    finally:
        server.MAX_CLIPS = old_cap
        server.CLIPS.clear()
        server.JOBS.clear()


def test_scan_tree_detects_same_size_same_mtime_replacement(tmp_path):
    import api

    target = tmp_path / "run"
    target.mkdir()
    victim = target / "scene.ply"
    victim.write_bytes(b"A" * 64)
    before = api._scan_tree(target)
    stat = victim.stat()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"B" * 64)
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(replacement, victim)
    after = api._scan_tree(target)
    assert before != after  # the inode changed even though size and mtime match


def test_publish_error_body_read_is_capped(tmp_path, monkeypatch):
    import orchestrator

    class CountingBody(io.BytesIO):
        def __init__(self, data):
            super().__init__(data)
            self.bytes_read = 0

        def read(self, size=-1):
            chunk = super().read(size)
            self.bytes_read += len(chunk)
            return chunk

    body = CountingBody(b"x" * 100000)

    class FakeOpener:
        def open(self, request, timeout=None):
            raise urllib.error.HTTPError(
                "https://example.invalid/publish", 500, "err", {}, body)

    monkeypatch.setattr(
        orchestrator.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    upload = tmp_path / "scene.spz"
    upload.write_bytes(b"data")
    with pytest.raises(RuntimeError):
        orchestrator._publish_upload(
            upload, base_url="https://example.invalid", token="t",
            scene_id="s", name="n", gaussians=1, first=True, final=True)
    assert body.bytes_read <= 8192
