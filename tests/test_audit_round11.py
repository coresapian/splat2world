"""Regression tests for the round 11 fixes: the trusted-proxy
chain handling in the filesystem API, the WebSocket subprotocol
position, and the F8.1 gitignore entry."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def _load_server_module():
    import importlib.util
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r11-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r11", ROOT / "wildtrack3d-live" / "server.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


def _api_client(monkeypatch, tmp_path, peer=("203.0.113.9", 50000), trusted=None):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.delenv("SPLAT2WORLD_API_TOKEN", raising=False)
    if trusted is None:
        monkeypatch.delenv("SPLAT2WORLD_TRUSTED_PROXIES", raising=False)
    else:
        monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", trusted)
    import api
    from fastapi.testclient import TestClient

    return TestClient(api.app, raise_server_exceptions=False, client=peer)


def _header_status(client, tmp_path, xff=None):
    headers = {"X-Forwarded-For": xff} if xff is not None else {}
    return client.get("/ply/header", params={"path": str(tmp_path / "x.ply")},
                      headers=headers).status_code


def test_appended_chain_spoof_is_refused(monkeypatch, tmp_path):
    """The client prepends a loopback claim; the trusted proxy
    appends what it observed. The identity is the rightmost
    untrusted entry, the real client, not the claim."""
    client = _api_client(monkeypatch, tmp_path, trusted="203.0.113.9")
    assert _header_status(client, tmp_path, "127.0.0.1, 198.51.100.7") == 401


def test_right_walk_through_two_trusted_proxies(monkeypatch, tmp_path):
    client = _api_client(monkeypatch, tmp_path,
                         trusted="203.0.113.9, 10.0.0.2")
    assert _header_status(client, tmp_path, "127.0.0.1, 10.0.0.2") == 404


def test_trusted_peer_without_chain_fails_closed(monkeypatch, tmp_path):
    """Round 13 (R3): the peer here is loopback, which is what
    makes the test discriminate. With a remote peer the old
    fall-back to the peer identity is refused anyway; with a
    loopback proxy peer the fall-back would credit every
    forwarded client with a loopback identity, so only this
    shape proves the missing chain fails closed."""
    client = _api_client(monkeypatch, tmp_path, peer=("127.0.0.1", 50000),
                         trusted="127.0.0.1")
    assert _header_status(client, tmp_path, None) == 401
    # The same loopback proxy may still speak for a loopback
    # client, and only for the client it names.
    assert _header_status(client, tmp_path, "127.0.0.1") == 404
    assert _header_status(client, tmp_path, "198.51.100.7") == 401


def test_forwarded_names_and_garbage_fail_closed(monkeypatch, tmp_path):
    client = _api_client(monkeypatch, tmp_path, trusted="203.0.113.9")
    assert _header_status(client, tmp_path, "localhost") == 401
    assert _header_status(client, tmp_path, "not-an-ip") == 401
    assert _header_status(client, tmp_path, "127.0.0.1, garbage") == 401


def test_ws_token_must_follow_the_marker(monkeypatch):
    server = _load_server_module()
    monkeypatch.setattr(server, "AUTH_TOKEN", "sekrit")
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    client = TestClient(server.app, raise_server_exceptions=False)
    # Token offered without the marker: refused.
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect(
                "/ws/live", headers={"host": "127.0.0.1:7860"},
                subprotocols=["sekrit"]):
            pass
    assert excinfo.value.code == 4401
    # Token before the marker instead of after it: refused.
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect(
                "/ws/live", headers={"host": "127.0.0.1:7860"},
                subprotocols=["sekrit", "wt3d-auth"]):
            pass
    assert excinfo.value.code == 4401
    # Marker immediately followed by the token: accepted.
    with client.websocket_connect(
            "/ws/live", headers={"host": "127.0.0.1:7860"},
            subprotocols=["wt3d-auth", "sekrit"]) as ws:
        assert ws.receive_json()["type"] == "error"


def test_run_live_env_is_gitignored():
    text = (ROOT / ".gitignore").read_text()
    assert "run_live.env" in text
    try:
        result = subprocess.run(
            ["git", "check-ignore", "-q", "wildtrack3d-live/run_live.env"],
            cwd=ROOT, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available")
    if result.returncode not in (0, 1):
        pytest.skip("not a git checkout")
    assert result.returncode == 0
