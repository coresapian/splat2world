"""Tests for the 2026-12-27 external audit hardening fixes."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accidental_rulers as ar


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://example.com/x",
    "http://127.0.0.1/admin",
    "http://[::1]/admin",
    "http://localhost/admin",
    "http://192.168.0.1/admin",
    "http://10.0.0.5/admin",
    "http://169.254.169.254/latest/meta-data/",
    "https://2130706433/admin",
])
def test_fetch_guard_blocks_non_public_urls(url):
    with pytest.raises(ValueError):
        ar._validate_public_url(url)


def test_fetch_guard_allows_public_ip():
    ar._validate_public_url("https://8.8.8.8/example")


def test_fetch_page_rejects_private_url_without_network():
    with pytest.raises(ValueError):
        ar.fetch_page("http://127.0.0.1:8000/secret")


def test_publish_upload_requires_https_except_loopback(tmp_path):
    import orchestrator

    payload = tmp_path / "scene.spz"
    payload.write_bytes(b"x")
    with pytest.raises(RuntimeError):
        orchestrator._publish_upload(
            payload,
            base_url="http://example.com",
            token="token",
            scene_id="scene",
            name="scene",
            gaussians=1,
            first=True,
            final=True,
        )


def test_live_server_defaults_to_loopback():
    source = (
        Path(__file__).resolve().parents[1] / "wildtrack3d-live" / "server.py"
    ).read_text()
    assert "default='127.0.0.1'" in source
    assert "WT3D_TOKEN" in source
    assert "MAX_LIVE_SESSIONS" in source
    assert "RETENTION_SECONDS" in source


def test_vite_dev_server_binds_loopback():
    source = (
        Path(__file__).resolve().parents[1] / "world-explorer" / "vite.config.ts"
    ).read_text()
    assert "0.0.0.0" not in source
    assert "127.0.0.1" in source


def test_nginx_has_csp_and_rate_limit():
    source = (
        Path(__file__).resolve().parents[1]
        / "world-explorer" / "deploy" / "world-explorer.nginx"
    ).read_text()
    assert "Content-Security-Policy" in source
    assert "limit_req" in source
