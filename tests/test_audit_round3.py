"""Regression tests for the round 3 external audit residuals."""

import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


def _load_server_module():
    import importlib.util
    import os
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r3-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r3",
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


# ------------------------------------------------------------------- S1

def test_eviction_skips_clips_in_use(tmp_path):
    server = _load_server_module()
    server.CLIPS.clear()
    server.JOBS.clear()
    old_cap = server.MAX_CLIPS
    server.MAX_CLIPS = 2
    try:
        for name in ("c0", "c1"):
            d = tmp_path / name
            d.mkdir()
            assert server._register_clip(name, {"dir": d, "n": 1})
            server._release_clip(name)  # creator finished, as an upload would
        held = server._acquire_clip("c0")
        assert held is not None
        d2 = tmp_path / "c2"
        d2.mkdir()
        assert server._register_clip("c2", {"dir": d2, "n": 1})
        # c0 was in use, so c1 (idle) was evicted instead.
        assert set(server.CLIPS) == {"c0", "c2"}
        assert not (tmp_path / "c1").exists()
        # With every remaining clip in use (c0 held by the test, c2
        # still holding its creator registration), registration is
        # refused rather than evicting an active clip.
        d3 = tmp_path / "c3"
        d3.mkdir()
        assert server._register_clip("c3", {"dir": d3, "n": 1}) is False
        assert set(server.CLIPS) == {"c0", "c2"}
        assert (tmp_path / "c0").exists()
    finally:
        server.MAX_CLIPS = old_cap
        server.CLIPS.clear()
        server.JOBS.clear()


def test_eviction_skips_clip_with_running_job(tmp_path):
    server = _load_server_module()
    server.CLIPS.clear()
    server.JOBS.clear()
    old_cap = server.MAX_CLIPS
    server.MAX_CLIPS = 1
    try:
        d = tmp_path / "busy"
        d.mkdir()
        assert server._register_clip("busy", {"dir": d, "n": 1})
        server._release_clip("busy")  # creator finished; the job hold remains
        server.JOBS["j1"] = {"state": "running", "cid": "busy"}
        d2 = tmp_path / "new"
        d2.mkdir()
        assert server._register_clip("new", {"dir": d2, "n": 1}) is False
        assert (tmp_path / "busy").exists()
    finally:
        server.MAX_CLIPS = old_cap
        server.CLIPS.clear()
        server.JOBS.clear()


def test_track_job_releases_slot_when_clip_is_gone():
    server = _load_server_module()
    server.JOBS.clear()
    server.CLIPS.clear()
    server.JOBS["job-x"] = {"state": "running", "progress": 0.0, "cid": "missing"}
    # The clip entry vanished before the thread started: the job must
    # still reach a terminal state instead of leaking as running.
    server._run_track_job("job-x", "missing", [[0, 0, 10, 10]], ["object"])
    assert server.JOBS["job-x"]["state"] == "error"


# ------------------------------------------------------------------- S2

def test_ws_text_cap_applies_to_whole_message():
    server = _load_server_module()
    # Image field early in the message, bulk after it: the old code
    # only measured a prefix and let this through the text cap.
    padded = '{"type":"detect","image_b64":"AAAA","pad":"' + "x" * 200000 + '"}'
    assert server._ws_text_error(padded) is None  # under the whole-message cap
    over_total = '{"image_b64":"' + "A" * (server.MAX_WS_MESSAGE_BYTES + 10) + '"}'
    assert server._ws_text_error(over_total) == "message too large"
    # A control message over the text cap without an image is refused.
    control = '{"type":"start","pad":"' + "x" * (server.MAX_WS_TEXT_BYTES + 10) + '"}'
    assert server._ws_text_error(control) == "message too large"
    assert server._ws_text_error('{"type":"start"}') is None


def test_decode_jpeg_pixel_cap_uses_header_before_decode(tmp_path):
    server = _load_server_module()
    pytest.importorskip("PIL")
    from PIL import Image

    big = Image.new("RGB", (6000, 4000), (10, 20, 30))  # 24M pixels
    path = tmp_path / "big.jpg"
    big.save(path, quality=60)
    data = path.read_bytes()
    with pytest.raises(ValueError):
        server.decode_jpeg(data, max_pixels=server.MAX_FRAME_PIXELS)
    small = Image.new("RGB", (64, 48), (1, 2, 3))
    small_path = tmp_path / "small.jpg"
    small.save(small_path)
    frame = server.decode_jpeg(small_path.read_bytes(), max_pixels=server.MAX_FRAME_PIXELS)
    assert frame.shape == (48, 64, 3)


# ------------------------------------------------------------- LOW: fetch

def test_fetch_follows_redirect_and_caps_final_body(monkeypatch):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redir":
                body = b"z" * 100000  # large redirect body, never read
                self.send_response(302)
                self.send_header("Location", "/final")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b"final body"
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
    monkeypatch.setattr(
        ar, "_resolve_global_addresses",
        lambda host, deadline=None: [ar.ipaddress.ip_address("127.0.0.1")],
    )
    try:
        assert ar._http_get(f"http://example.com:{port}/redir") == "final body"
    finally:
        server.shutdown()


def test_fetch_total_deadline(monkeypatch):
    monkeypatch.setattr(ar, "_TOTAL_FETCH_SECONDS", 0.0)
    with pytest.raises(TimeoutError):
        ar._http_get("https://example.com/page")


# --------------------------------------------------------------- LOW: api

def test_validate_detects_tree_change_during_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text(json.dumps({"dry_run": False}))
    outside_dir = tmp_path.parent / "swap-in"
    outside_dir.mkdir(exist_ok=True)

    import api

    class FakeReport:
        output_dir = str(run_dir)
        verdict = "pass"
        checks = []

        def exit_code(self):
            return 0

    def fake_validate_run(*args, **kwargs):
        # A local writer swaps in an escaping symlink mid-validation.
        (run_dir / "swapped").symlink_to(outside_dir, target_is_directory=True)
        return FakeReport()

    monkeypatch.setattr(api.validate, "validate_run", fake_validate_run)
    from fastapi.testclient import TestClient

    client = TestClient(api.app, raise_server_exceptions=False)
    response = client.get("/validate", params={"output_dir": str(run_dir)})
    assert response.status_code == 403


def test_forwarded_headers_require_token(monkeypatch, tmp_path):
    """Round 10 replaced the enumerated header refusal with a
    trusted-proxy allowlist: forwarded headers from an untrusted
    peer are ignored (the peer's own identity decides), a remote
    peer cannot claim a loopback forwarded identity, and only a
    proxy named in SPLAT2WORLD_TRUSTED_PROXIES may speak for
    another client."""
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.delenv("SPLAT2WORLD_API_TOKEN", raising=False)
    monkeypatch.delenv("SPLAT2WORLD_TRUSTED_PROXIES", raising=False)
    import api
    from fastapi.testclient import TestClient

    client = TestClient(api.app, raise_server_exceptions=False)
    plain = client.get("/ply/header", params={"path": str(tmp_path / "x.ply")})
    assert plain.status_code == 404  # loopback client, no proxy headers
    # Untrusted peer: the header is ignored, identity is the peer.
    proxied = client.get(
        "/ply/header",
        params={"path": str(tmp_path / "x.ply")},
        headers={"X-Forwarded-For": "203.0.113.9"},
    )
    assert proxied.status_code == 404
    # A remote peer claiming a loopback forwarded identity is
    # still refused: the header does not help it.
    remote = TestClient(api.app, raise_server_exceptions=False,
                        client=("203.0.113.9", 50000))
    spoof = remote.get(
        "/ply/header",
        params={"path": str(tmp_path / "x.ply")},
        headers={"X-Forwarded-For": "127.0.0.1"},
    )
    assert spoof.status_code == 401
    # The same remote peer is refused outright without any header.
    assert remote.get("/ply/header",
                      params={"path": str(tmp_path / "x.ply")}).status_code == 401
    # An allowlisted proxy may speak for a loopback client, and
    # only for the client it names.
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "203.0.113.9")
    trusted = remote.get(
        "/ply/header",
        params={"path": str(tmp_path / "x.ply")},
        headers={"X-Forwarded-For": "127.0.0.1"},
    )
    assert trusted.status_code == 404
    forwarded_remote = remote.get(
        "/ply/header",
        params={"path": str(tmp_path / "x.ply")},
        headers={"X-Forwarded-For": "198.51.100.7"},
    )
    assert forwarded_remote.status_code == 401


# ----------------------------------------------------------- LOW: publish

def test_publish_opener_is_scoped_and_proxyless(monkeypatch, tmp_path):
    import orchestrator

    built = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, size=-1):
            return b"{}"

    class FakeOpener:
        def open(self, request, timeout=None):
            built["url"] = request.full_url
            built["auth"] = request.get_header("Authorization")
            return FakeResponse()

    def fake_build_opener(*handlers):
        built["handlers"] = handlers
        return FakeOpener()

    monkeypatch.setattr(
        orchestrator.urllib.request, "build_opener", fake_build_opener)
    payload = tmp_path / "scene.spz"
    payload.write_bytes(b"x")
    orchestrator._publish_upload(
        payload, base_url="https://example.com", token="t", scene_id="s",
        name="s", gaussians=1, first=True, final=True)
    assert built["url"] == "https://example.com/api/publish"
    assert built["auth"] == "Bearer t"
    handler_types = [type(h).__name__ for h in built["handlers"]]
    assert "ProxyHandler" in handler_types  # explicit empty proxy map
