"""Regression tests for the round 7 external audit residual (W1)
and the two minors (clip_first 404, upload cleanup)."""

import socket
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

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r7-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r7",
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


# ------------------------------------------------------------------- W1

def test_tls_drip_cleanup_reaches_the_handshake(monkeypatch):
    """The peer accepts TCP, reads the ClientHello, then drips a
    partial handshake record and stalls. The fetch must hit its
    deadline AND the cleanup must actually close the connection:
    the server observes the close shortly after the deadline. On
    the round 6 code the shutdown landed on the detached raw socket
    and the server saw the connection held open by the abandoned
    handshake worker."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    observed = {}

    def serve():
        try:
            conn, _ = listener.accept()
            with conn:
                accepted_at = time.monotonic()
                conn.settimeout(2)
                conn.recv(65536)  # the ClientHello
                # Drip handshake fragments repeatedly, each well
                # inside the client's socket timeout, while watching
                # for the close. On the round 6 code the handshake
                # keeps consuming fragments (the socket timeout
                # never fires) and the deadline cleanup cannot reach
                # the socket, so no close is observed; a single
                # fragment followed by a stall did not discriminate,
                # because the socket timeout closed that connection
                # anyway. On the fixed code the cleanup shuts the
                # handshaking connection down at the deadline.
                conn.settimeout(0.25)
                while time.monotonic() - accepted_at < 8:
                    try:
                        conn.sendall(b"\x16\x03\x03\x00\x2a")
                    except OSError:
                        observed["closed_at"] = time.monotonic() - accepted_at
                        return
                    try:
                        data = conn.recv(4096)
                        if not data:
                            observed["closed_at"] = time.monotonic() - accepted_at
                            return
                    except socket.timeout:
                        pass
                    except OSError:
                        observed["closed_at"] = time.monotonic() - accepted_at
                        return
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
            ar._http_get(f"https://example.com:{port}/drip")
    finally:
        listener.close()
    assert time.monotonic() - started < 5  # the fetch hit its deadline
    # The server must observe the close promptly after it, not hold
    # the connection until its own 8 second timeout.
    deadline_wait = time.monotonic() + 4
    while "closed_at" not in observed and time.monotonic() < deadline_wait:
        time.sleep(0.05)
    assert "closed_at" in observed, "server never saw the connection close"
    assert observed["closed_at"] < 3.5


# ---------------------------------------------------------------- minors

def test_clip_first_missing_frame_is_404_not_500(tmp_path):
    server = _load_server_module()
    server.CLIPS.clear()
    d = tmp_path / "noframe"
    (d / "frames").mkdir(parents=True)  # no 0000.jpg
    assert server._register_clip("noframe", {"dir": d, "n": 1})
    server._release_clip("noframe")
    response = server.clip_first("noframe")
    assert response.status_code == 404
    assert server.CLIPS["noframe"]["uses"] == 0  # hold released


def test_upload_worker_unhandled_error_cleans_up(tmp_path, monkeypatch):
    """An error the worker does not handle (here the decoder import
    failing) must not leave a registered clip or its directory."""
    import asyncio

    server = _load_server_module()
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server, "MODEL", object())
    server.CLIPS.clear()
    # No wilddet3d in this environment: the import inside the worker
    # raises, which is exactly the unhandled path.
    monkeypatch.delitem(sys.modules, "wilddet3d", raising=False)
    monkeypatch.delitem(sys.modules, "wilddet3d.tracker", raising=False)

    class FakeUpload:
        filename = "clip.mp4"

        async def read(self, n=-1):
            return b""

    with pytest.raises(Exception):
        asyncio.run(server.upload_clip(FakeUpload()))
    assert server.CLIPS == {}
    assert list(tmp_path.glob("clip-*")) == []
