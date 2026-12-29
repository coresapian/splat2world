"""Regression tests for the round 13 round-11 residuals: R1 the
trusted-proxy list is parsed, canonicalised, and refused at
startup when invalid; R2 duplicate forwarded header lines; the
ASCII-only subprotocol charset check; F8.1 TLS defaults ignored."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def _api_client(monkeypatch, tmp_path, peer, trusted):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.delenv("SPLAT2WORLD_API_TOKEN", raising=False)
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", trusted)
    import api
    from fastapi.testclient import TestClient

    return TestClient(api.app, raise_server_exceptions=False, client=peer)


def _status(client, tmp_path, headers=None):
    return client.get("/ply/header", params={"path": str(tmp_path / "x.ply")},
                      headers=headers or {}).status_code


# --------------------------------------------------------------- R1

def test_expanded_ipv6_trusted_entry_matches_its_peer(monkeypatch, tmp_path):
    """The config writes ::1 in expanded form; the peer arrives
    compressed. Canonicalisation makes them meet, so the chain is
    honoured and the remote forwarded client is refused. Before
    the fix the entry never matched, the proxy counted as a
    direct loopback peer, and the remote client was served."""
    client = _api_client(monkeypatch, tmp_path, ("::1", 50000),
                         "0:0:0:0:0:0:0:1")
    assert _status(client, tmp_path,
                   {"X-Forwarded-For": "198.51.100.7"}) == 401
    assert _status(client, tmp_path,
                   {"X-Forwarded-For": "127.0.0.1"}) == 404


def test_invalid_proxy_entries_warn_and_refuse_at_startup(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES",
                       "localhost, 10.0.0.0/8, 127.0.0.1:8080, 127.0.0.1")
    import api

    assert api._invalid_proxy_entries() == [
        "localhost", "10.0.0.0/8", "127.0.0.1:8080"]
    assert api._trusted_proxies() == {"127.0.0.1"}
    assert "not an IP address" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="not IP addresses"):
        api._validate_proxy_config()
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "127.0.0.1")
    api._validate_proxy_config()  # a clean list starts fine


# --------------------------------------------------------------- R2

def test_duplicate_forwarded_header_lines_form_one_chain(monkeypatch, tmp_path):
    client = _api_client(monkeypatch, tmp_path, ("203.0.113.9", 50000),
                         "203.0.113.9")
    # Two header lines: the client's prepended claim, then the
    # proxy's own appended observation. Both lines count, in
    # order, so the identity is the real client.
    spoof = client.get(
        "/ply/header", params={"path": str(tmp_path / "x.ply")},
        headers=[("x-forwarded-for", "127.0.0.1"),
                 ("x-forwarded-for", "198.51.100.7")])
    assert spoof.status_code == 401
    legit = client.get(
        "/ply/header", params={"path": str(tmp_path / "x.ply")},
        headers=[("x-forwarded-for", "127.0.0.1")])
    assert legit.status_code == 404


# --------------------------------------------------------------- charset

def test_subprotocol_charset_is_ascii_only():
    import importlib.util
    import os
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r13-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r13", ROOT / "wildtrack3d-live" / "server.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    travels = module._token_travels_in_subprotocol
    assert travels("plain-Token.123_~") is True
    # 'ö' passes str.isalnum; it must not pass here.
    assert travels("tökén") is False
    assert travels("has space") is False
    assert travels("") is False


# --------------------------------------------------------------- F8.1

def test_tls_defaults_are_gitignored():
    text = (ROOT / ".gitignore").read_text()
    assert "tls/key.pem" in text and "tls/cert.pem" in text
    try:
        for path in ("wildtrack3d-live/app/tls/key.pem",
                     "wildtrack3d-live/tls/cert.pem"):
            result = subprocess.run(["git", "check-ignore", "-q", path],
                                    cwd=ROOT, capture_output=True, timeout=30)
            if result.returncode not in (0, 1):
                pytest.skip("not a git checkout")
            assert result.returncode == 0, path
    except OSError:
        pytest.skip("git not available")
