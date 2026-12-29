"""Round 14 follow-up: the round 13 re-review LOW tails (board
update 337). Unspecified trusted entries refused, IPv4-mapped
and scope-id normalisation, the startup refusal proven through
the real lifespan hook, and *.key ignored anywhere."""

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


def _status(client, tmp_path, chain):
    headers = {"X-Forwarded-For": chain} if chain else {}
    return client.get("/ply/header", params={"path": str(tmp_path / "x.ply")},
                      headers=headers).status_code


# ------------------------------------------------- unspecified entries

def test_unspecified_entries_are_refused(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "0.0.0.0, ::, 127.0.0.1")
    import api

    assert api._invalid_proxy_entries() == ["0.0.0.0", "::"]
    assert api._trusted_proxies() == {"127.0.0.1"}
    assert "unspecified" in capsys.readouterr().err


# ------------------------------------------------- normalisation

def test_canonical_ip_normalises_mapped_and_scoped_forms():
    import api

    assert api._canonical_ip("::ffff:127.0.0.1") == "127.0.0.1"
    assert api._canonical_ip("fe80::1%eth0") == "fe80::1"
    assert api._canonical_ip("0:0:0:0:0:0:0:1") == "::1"
    assert api._canonical_ip("not-an-ip") is None


def test_ipv4_mapped_entry_trusts_its_ipv4_peer(monkeypatch, tmp_path):
    """The config names the loopback proxy in IPv4-mapped form;
    the peer arrives as plain IPv4. Before normalisation the
    entry never matched and the remote forwarded client was
    served on the proxy's loopback identity."""
    client = _api_client(monkeypatch, tmp_path, ("127.0.0.1", 50000),
                         "::ffff:127.0.0.1")
    assert _status(client, tmp_path, "198.51.100.7") == 401
    assert _status(client, tmp_path, "127.0.0.1") == 404


# ------------------------------------------------- the real startup hook

def test_startup_refusal_fires_through_the_lifespan_hook(monkeypatch, tmp_path):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "localhost")
    import api
    from fastapi.testclient import TestClient

    with pytest.raises(RuntimeError, match="not usable"):
        with TestClient(api.app):
            pass
    # A clean list starts and serves.
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "127.0.0.1")
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200


# ------------------------------------------------- *.key anywhere

def test_private_keys_ignored_anywhere():
    try:
        for path, expected in (("elsewhere/deep/secret.key", 0),
                               ("wildtrack3d-live/app/tls/key.pem", 0),
                               ("api.py", 1)):
            result = subprocess.run(["git", "check-ignore", "-q", path],
                                    cwd=ROOT, capture_output=True, timeout=30)
            if result.returncode not in (0, 1):
                pytest.skip("not a git checkout")
            assert result.returncode == expected, path
    except OSError:
        pytest.skip("git not available")
    assert "\n*.key\n" in "\n" + (ROOT / ".gitignore").read_text()
