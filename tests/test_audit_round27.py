"""Regression tests for audit round 27: the two findings from the
live deployment verification of main 658058b.

Finding 1 (page lockout): with an auth token set, the middleware
gated GET / itself, so a cold browser could never load the page
whose script reads the token from browser storage. The page is now
exempt; every API path stays gated.

Finding 2 (detailed status unreachable): the middleware required
the auth credential while the status handler compared that same
credential against WT3D_STATUS_TOKEN, so with two different tokens
the detailed view could never be served. The status path now also
accepts its own token.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
HOST = {"host": "127.0.0.1:7860"}


def _load_server_module():
    import importlib.util
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r27-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r27", ROOT / "wildtrack3d-live" / "server.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


def _client(monkeypatch, server):
    monkeypatch.setattr(server, "AUTH_TOKEN", "auth-cred")
    from fastapi.testclient import TestClient

    return TestClient(server.app, raise_server_exceptions=False)


# ------------------------------------------------------- finding 1

def test_page_loads_without_token_api_stays_gated(monkeypatch):
    server = _load_server_module()
    client = _client(monkeypatch, server)
    page = client.get("/", headers=HOST)
    assert page.status_code == 200
    assert "<html" in page.text.lower()
    # The APIs the page drives stay gated.
    assert client.get("/api/status", headers=HOST).status_code == 401
    assert client.post("/api/clips", headers=HOST).status_code == 401
    assert client.get(
        "/api/clips/abc/first.jpg", headers=HOST).status_code == 401
    # And the page answers for an authenticated caller too.
    ok = client.get("/", headers={**HOST, "x-wt3d-token": "auth-cred"})
    assert ok.status_code == 200


def test_page_exemption_is_method_scoped(monkeypatch):
    server = _load_server_module()
    client = _client(monkeypatch, server)
    # Only reads of the page are exempt; a write to / is still refused
    # by the middleware before routing.
    assert client.post("/", headers=HOST).status_code == 401


# ------------------------------------------------------- finding 2

def test_status_path_accepts_its_own_token(monkeypatch):
    server = _load_server_module()
    monkeypatch.setenv("WT3D_STATUS_TOKEN", "status-cred")
    client = _client(monkeypatch, server)
    # The status token alone now reaches the handler, which grants
    # the detailed view.
    detailed = client.get(
        "/api/status", headers={**HOST, "x-wt3d-token": "status-cred"})
    assert detailed.status_code == 200
    body = detailed.json()
    assert "provenance" in body and "log" in body
    # The auth token still gets only the public shape.
    public = client.get(
        "/api/status", headers={**HOST, "x-wt3d-token": "auth-cred"})
    assert public.status_code == 200
    assert "provenance" not in public.json()
    # Neither credential, or a wrong one, is still refused.
    assert client.get("/api/status", headers=HOST).status_code == 401
    wrong = client.get(
        "/api/status", headers={**HOST, "x-wt3d-token": "nope"})
    assert wrong.status_code == 401
    # The status token opens no other path.
    other = client.get(
        "/api/clips/abc/first.jpg",
        headers={**HOST, "x-wt3d-token": "status-cred"})
    assert other.status_code == 401


def test_status_token_alternative_needs_configuration(monkeypatch):
    server = _load_server_module()
    monkeypatch.delenv("WT3D_STATUS_TOKEN", raising=False)
    client = _client(monkeypatch, server)
    # With no status token configured, nothing but the auth token
    # passes the middleware, exactly as before this round.
    attempt = client.get(
        "/api/status", headers={**HOST, "x-wt3d-token": "status-cred"})
    assert attempt.status_code == 401
    ok = client.get(
        "/api/status", headers={**HOST, "x-wt3d-token": "auth-cred"})
    assert ok.status_code == 200
    assert "provenance" not in ok.json()
