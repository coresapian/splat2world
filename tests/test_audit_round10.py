"""Regression tests for the round 10 reconciliation of the
auditor's round 8 residuals."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def _load_server_module():
    import importlib.util
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r10-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r10", ROOT / "wildtrack3d-live" / "server.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


# --------------------------------------- live server token handling

def test_live_http_token_non_ascii_is_401_not_500(monkeypatch):
    server = _load_server_module()
    monkeypatch.setattr(server, "AUTH_TOKEN", "sekrit")
    from fastapi.testclient import TestClient

    client = TestClient(server.app, raise_server_exceptions=False)
    bad = client.get("/api/status", headers={"host": "127.0.0.1:7860",
                                             "x-wt3d-token": b"t\xc3\xb6k\xc3\xa9n"})
    assert bad.status_code == 401
    good = client.get("/api/status", headers={"host": "127.0.0.1:7860",
                                              "x-wt3d-token": "sekrit"})
    assert good.status_code == 200


def test_ws_query_token_rejected_header_and_subprotocol_accepted(monkeypatch):
    server = _load_server_module()
    monkeypatch.setattr(server, "AUTH_TOKEN", "sekrit")
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    client = TestClient(server.app, raise_server_exceptions=False)
    # Query-string token: refused (it leaks into logs).
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect(
                "/ws/live?token=sekrit", headers={"host": "127.0.0.1:7860"}):
            pass
    assert excinfo.value.code == 4401
    # Header token: accepted (the model is not loaded in the test
    # environment, so the first message is the not-loaded error).
    with client.websocket_connect(
            "/ws/live", headers={"host": "127.0.0.1:7860",
                                 "x-wt3d-token": "sekrit"}) as ws:
        assert ws.receive_json()["type"] == "error"
    # Subprotocol token (the browser path): accepted the same way.
    with client.websocket_connect(
            "/ws/live", headers={"host": "127.0.0.1:7860"},
            subprotocols=["wt3d-auth", "sekrit"]) as ws:
        assert ws.receive_json()["type"] == "error"
    # Wrong subprotocol token: refused.
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect(
                "/ws/live", headers={"host": "127.0.0.1:7860"},
                subprotocols=["wt3d-auth", "nope"]):
            pass
    assert excinfo.value.code == 4401


def test_status_token_non_ascii_does_not_500(monkeypatch):
    server = _load_server_module()
    monkeypatch.setenv("WT3D_STATUS_TOKEN", "sekrit")
    from fastapi.testclient import TestClient

    client = TestClient(server.app, raise_server_exceptions=False)
    response = client.get("/api/status", headers={"host": "127.0.0.1:7860",
                                                  "x-wt3d-token": b"t\xc3\xb6k\xc3\xa9n"})
    assert response.status_code == 200  # minimal view, no crash
    assert "provenance" not in response.json()


# --------------------------------------- api token + scan failures

def test_api_token_non_ascii_is_401_not_500(monkeypatch, tmp_path):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("SPLAT2WORLD_API_TOKEN", "test-token")
    import api
    from fastapi.testclient import TestClient

    client = TestClient(api.app, raise_server_exceptions=False)
    bad = client.get("/ply/header", params={"path": str(tmp_path / "x.ply")},
                     headers={"x-splat2world-token": b"t\xc3\xb6k\xc3\xa9n"})
    assert bad.status_code == 401
    good = client.get("/ply/header", params={"path": str(tmp_path / "x.ply")},
                      headers={"x-splat2world-token": "test-token"})
    assert good.status_code == 404


def test_scan_tree_fails_closed_on_unreadable_subdir(monkeypatch, tmp_path):
    import api

    run_dir = tmp_path / "run"
    sub = run_dir / "sub"
    sub.mkdir(parents=True)
    (sub / "f.txt").write_text("x")
    real_scandir = os.scandir

    def flaky(path):
        if Path(path) == sub:
            raise PermissionError("denied")
        return real_scandir(path)

    monkeypatch.setattr(api.os, "scandir", flaky)
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        api._scan_tree(run_dir)
    assert excinfo.value.status_code == 403
