"""Regression tests for round 16 (board update 350): a direct
IPv4-mapped loopback peer counts as local, scoped trusted
entries are refused rather than conflated, the lifespan is the
constructor's, *.pem is ignored anywhere, and the header comment
documents the full trusted-entry rule."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def _api_client(monkeypatch, tmp_path, peer, trusted=""):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.delenv("SPLAT2WORLD_API_TOKEN", raising=False)
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", trusted)
    import api
    from fastapi.testclient import TestClient

    return TestClient(api.app, raise_server_exceptions=False, client=peer)


def test_direct_mapped_loopback_peer_is_local(monkeypatch, tmp_path):
    """A socket peer can arrive as ::ffff:127.0.0.1; the mapped
    form does not report itself loopback, so the direct check
    refused a local client before canonicalisation."""
    client = _api_client(monkeypatch, tmp_path, ("::ffff:127.0.0.1", 50000))
    status = client.get(
        "/ply/header", params={"path": str(tmp_path / "x.ply")}).status_code
    assert status == 404  # served (the file is simply absent)


def test_scoped_entry_is_refused_not_conflated(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "fe80::1%eth0, 127.0.0.1")
    import api

    assert api._invalid_proxy_entries() == ["fe80::1%eth0"]
    assert api._trusted_proxies() == {"127.0.0.1"}
    assert "scope id" in capsys.readouterr().err
    # Wire values keep the round 14 normalisation; only config
    # entries are refused, since a config entry is a claim about
    # a peer and the scope makes it unmatchable.
    assert api._canonical_ip("fe80::1%eth0") == "fe80::1"


def test_lifespan_is_the_constructors():
    """FastAPI merges a constructor lifespan into its own wrapper,
    so identity is not checkable; what the re-review objected to
    was the post-creation router assignment, and that is what
    this pins: the constructor carries the lifespan, and no
    router assignment remains. (That the hook actually runs is
    proven through a real startup in the round 14 follow-up
    tests.)"""
    source = (ROOT / "api.py").read_text()
    assert "lifespan=_lifespan" in source
    assert "app.router.lifespan_context" not in source
    import api
    assert api.app.router.lifespan_context is not None


def test_pem_ignored_anywhere():
    text = (ROOT / ".gitignore").read_text()
    assert "\n*.pem\n" in "\n" + text
    try:
        for path, expected in (("elsewhere/server.pem", 0),
                               ("notes.txt", 1)):
            result = subprocess.run(["git", "check-ignore", "-q", path],
                                    cwd=ROOT, capture_output=True, timeout=30)
            if result.returncode not in (0, 1):
                pytest.skip("not a git checkout")
            assert result.returncode == expected, path
    except OSError:
        pytest.skip("git not available")


def test_header_comment_documents_the_full_rule():
    text = (ROOT / "api.py").read_text()
    assert "scope ids are not accepted" in text
    assert "IPv4-mapped" in text
    assert "unspecified addresses" in text
