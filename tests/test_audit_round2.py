"""Regression tests for the round 2 external audit residuals."""

import http.server
import json
import socket
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


# ---------------------------------------------------------------- R1 SSRF

@pytest.mark.parametrize("url", [
    "http://100.64.0.1/admin",          # carrier-grade NAT range
    "http://100.127.255.254/admin",     # carrier-grade NAT range, top end
    "http://192.0.2.1/admin",           # documentation range, not global
    "http://198.51.100.7/admin",        # documentation range, not global
])
def test_fetch_guard_rejects_non_global_addresses(url):
    with pytest.raises(ValueError):
        ar._validate_public_url(url)


def test_resolver_called_once_and_address_pinned(monkeypatch):
    """DNS rebinding regression: the resolver answers a public address
    first and a loopback address on any later call. The fetch must use
    the first answer and never resolve again for that request."""
    body = b"pinned fetch works"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    calls = {"n": 0}

    def fake_resolve(host, deadline=None):
        calls["n"] += 1
        if calls["n"] > 1:
            raise AssertionError("host resolved again after validation")
        return [ar.ipaddress.ip_address("127.0.0.1")]

    # The local stand-in for a public host: the resolver is patched to
    # a loopback address. What is under test is that exactly one
    # resolution happens per request and the connection goes to the
    # address that resolution returned.
    monkeypatch.setattr(ar, "_resolve_global_addresses", fake_resolve)
    try:
        text = ar._http_get(f"http://example.com:{port}/page")
    finally:
        server.shutdown()
    assert text == "pinned fetch works"
    assert calls["n"] == 1


def test_pinned_connection_refuses_peer_mismatch(monkeypatch):
    class FakeSocket:
        def setsockopt(self, *args):
            pass

        def getpeername(self):
            return ("127.0.0.2", 80)

        def close(self):
            pass

    monkeypatch.setattr(
        ar.socket, "create_connection", lambda *a, **k: FakeSocket())
    conn = ar._PinnedHTTPConnection(
        "example.com", port=80, pinned_ip="127.0.0.1")
    with pytest.raises(OSError):
        conn.connect()


# ------------------------------------------------------- R3 filesystem API

def test_validate_rejects_child_symlink_escaping_roots(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text(json.dumps({"dry_run": False}))
    outside = tmp_path.parent / "outside-secret.txt"
    outside.write_text("secret")
    (run_dir / "metadata-link.json").symlink_to(outside)
    # A symlink inside the run tree that resolves outside the roots:
    escape_dir = tmp_path.parent / "escape"
    escape_dir.mkdir(exist_ok=True)
    (run_dir / "linked").symlink_to(escape_dir, target_is_directory=True)

    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/validate", params={"output_dir": str(run_dir)})
    assert response.status_code == 403


def test_api_token_required_when_configured(monkeypatch, tmp_path):
    import os

    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("SPLAT2WORLD_API_TOKEN", "test-token")
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/ply/header", params={"path": str(tmp_path / "x.ply")}).status_code == 401
    response = client.get(
        "/ply/header",
        params={"path": str(tmp_path / "x.ply")},
        headers={"Authorization": "Bearer test-token"},
    )
    assert response.status_code == 404  # passed auth, file simply missing
    assert client.get("/health").status_code == 200


# ------------------------------------------------------------- R2 live app

def _load_server_module():
    import importlib.util
    import os
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r2-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r2",
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


def test_host_allowlist_is_fixed_not_request_derived():
    server = _load_server_module()
    assert server._host_allowed("127.0.0.1:7860")
    assert server._host_allowed("localhost")
    assert not server._host_allowed("rebinding.example.com")
    assert not server._host_allowed("evil.example:7860")
    # An Origin naming the attacker's own host is rejected even though
    # it would match that request's Host header.
    assert not server._origin_allowed("http://rebinding.example.com")
    assert server._origin_allowed("http://127.0.0.1:7860")
    assert server._origin_allowed(None)


def test_clip_cap_evicts_oldest_atomically(tmp_path):
    server = _load_server_module()
    server.CLIPS.clear()
    old_cap = server.MAX_CLIPS
    server.MAX_CLIPS = 2
    try:
        for i in range(3):
            d = tmp_path / f"clip-{i}"
            d.mkdir()
            server._register_clip(f"c{i}", {"dir": d, "n": 0})
            server._release_clip(f"c{i}")  # creator finished, as an upload would
        assert list(server.CLIPS) == ["c1", "c2"]
        assert not (tmp_path / "clip-0").exists()  # evicted data removed
    finally:
        server.MAX_CLIPS = old_cap
        server.CLIPS.clear()


def test_retention_only_removes_owned_expired_dirs(tmp_path, monkeypatch):
    import os
    import time

    server = _load_server_module()
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server, "RETENTION_SECONDS", 60.0)
    old = time.time() - 7200
    owned = tmp_path / "clip-old"
    owned.mkdir()
    foreign = tmp_path / "unrelated-dir"
    foreign.mkdir()
    fresh = tmp_path / "live-fresh"
    fresh.mkdir()
    for p in (owned, foreign):
        os.utime(p, (old, old))
    server.CLIPS.clear()
    server.LIVE.clear()
    server._cleanup_runs()
    assert not owned.exists()
    assert foreign.exists()   # not owned by the server: untouched
    assert fresh.exists()     # not expired: untouched


# ------------------------------------------------------------------ F4

def test_publish_rejects_non_http_scheme_and_userinfo(tmp_path):
    import orchestrator

    payload = tmp_path / "scene.spz"
    payload.write_bytes(b"x")
    for bad in ("ftp://localhost/x", "http://user@127.0.0.1/x",
                "https://user@example.com/x", "http://127.0.0.1.evil.example/x"):
        with pytest.raises(RuntimeError):
            orchestrator._publish_upload(
                payload, base_url=bad, token="t", scene_id="s", name="s",
                gaussians=1, first=True, final=True)


def test_publish_never_forwards_authorization_on_redirect(tmp_path):
    import orchestrator

    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append((self.path, self.headers.get("Authorization")))
            if self.path == "/api/publish":
                self.send_response(302)
                self.send_header("Location", "/target")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    payload = tmp_path / "scene.spz"
    payload.write_bytes(b"x")
    try:
        with pytest.raises(Exception):
            orchestrator._publish_upload(
                payload, base_url=f"http://127.0.0.1:{port}", token="secret-t",
                scene_id="s", name="s", gaussians=1, first=True, final=True)
    finally:
        server.shutdown()
    assert [h[0] for h in hits] == ["/api/publish"]  # redirect never followed


# ------------------------------------------------------------------ F5/F7

def test_splat_packages_pinned_to_commit():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert "splat-packages @ git+ssh://git@github.com/coresapian/splat-packages.git@93db9ca7a9ba63427ef0869bcba337b2400a8742" in text


def test_trellis_model_revision_pinned():
    import trellis2_completion

    assert trellis2_completion.TRELLIS2_MODEL_REVISION == "af44b45f2e35a493886929c6d786e563ec68364d"


def test_nginx_limit_zone_is_a_real_directive():
    lines = (
        Path(__file__).resolve().parents[1]
        / "world-explorer" / "deploy" / "world-explorer.nginx"
    ).read_text().splitlines()
    assert any(
        line.strip().startswith("limit_req_zone $binary_remote_addr zone=world_explorer:10m")
        for line in lines
    )
