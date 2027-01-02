"""Regression tests for the round 9 external audit findings
(F5, F7, F8, F9, F10)."""

import os
import re
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def _load_server_module():
    import importlib.util
    import tempfile

    os.environ.setdefault("WT3D_RUNS", tempfile.mkdtemp(prefix="wt3d-r9-"))
    spec = importlib.util.spec_from_file_location(
        "wt3d_live_server_r9", ROOT / "wildtrack3d-live" / "server.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        pytest.skip("live server dependencies not installed")
    return module


# ------------------------------------------------------------------ F5

def test_api_and_mcp_dependencies_have_upper_bounds():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = data["project"]["optional-dependencies"]
    for group in ("api", "mcp"):
        for dep in groups[group]:
            assert "<" in dep, f"{group} dependency has no upper bound: {dep}"
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "==" not in line:
            assert "<" in line, f"requirements floor without upper bound: {line}"


def test_checkpoint_sha256_compared_when_pinned(tmp_path, monkeypatch):
    import types

    server = _load_server_module()
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(b"checkpoint bytes")
    monkeypatch.setattr(server, "CKPT", str(ckpt))
    monkeypatch.setattr(server, "MODEL", None)
    monkeypatch.setattr(server, "MODEL_ERROR", None)

    tracker = types.ModuleType("wilddet3d.tracker")

    class FakeModel:
        provenance = {}

    tracker.WildTrack3D = types.SimpleNamespace(
        from_checkpoint=lambda path: FakeModel())
    wilddet = types.ModuleType("wilddet3d")
    wilddet.tracker = tracker
    monkeypatch.setitem(sys.modules, "wilddet3d", wilddet)
    monkeypatch.setitem(sys.modules, "wilddet3d.tracker", tracker)

    import hashlib

    good = hashlib.sha256(b"checkpoint bytes").hexdigest()
    monkeypatch.setenv("WT3D_CHECKPOINT_SHA256", "0" * 64)
    server.load_model()
    assert server.MODEL is None  # mismatch refuses the load
    assert "does not match" in (server.MODEL_ERROR or "")

    monkeypatch.setenv("WT3D_CHECKPOINT_SHA256", good)
    monkeypatch.setattr(server, "MODEL_ERROR", None)
    server.load_model()
    assert server.MODEL is not None
    assert server.PROVENANCE["checkpoint_sha256"] == good


# ------------------------------------------------------------------ F7

def test_nginx_hardening_settings():
    text = (ROOT / "world-explorer" / "deploy" / "world-explorer.nginx").read_text()
    # rate limiting on /, /assets/ and /scenes/ in both server blocks
    assert text.count("limit_req zone=world_explorer") >= 6
    assert "Strict-Transport-Security" in text
    assert "form-action 'self'" in text
    assert "max-age=2592000" not in text  # stale-scene cache lifetime is gone


# ------------------------------------------------------------------ F8

_PRIVATE_HOST = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?!/)")
_TAILNET_NAME = re.compile(r"\.ts\.net\b")


def test_no_private_or_tailnet_literals_in_code():
    offenders = []
    for path in ROOT.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(ROOT)
        if rel.parts[0] in ("tests", ".git", "__pycache__", ".pytest_cache"):
            continue
        # Installed dependency and build trees are gitignored and
        # are not shipped code: scanning them makes the suite fail
        # on any machine that has run npm ci or created a venv.
        if any(
            part in ("node_modules", "dist", "venv") or part.startswith(".venv")
            for part in rel.parts
        ):
            continue
        if path.suffix not in (".py", ".sh", ".js", ".ts", ".html", ".conf"):
            continue
        text = path.read_text(errors="ignore")
        for pattern in (_PRIVATE_HOST, _TAILNET_NAME):
            for match in pattern.finditer(text):
                offenders.append(f"{rel}: {match.group(0)}")
    assert offenders == [], f"private or tailnet literals in code: {offenders}"


def test_run_live_reads_identifiers_from_environment():
    script = (ROOT / "wildtrack3d-live" / "run_live.sh").read_text()
    assert "WT3D_HOME" in script
    assert "run_live.env.example" in script
    example = (ROOT / "wildtrack3d-live" / "run_live.env.example").read_text()
    for name in ("WT3D_HOME", "WT3D_TLS_CERT", "WT3D_CHECKPOINT_SHA256", "WT3D_STATUS_TOKEN"):
        assert name in example


# ------------------------------------------------------------------ F9

def _request(headers=()):
    from starlette.requests import Request

    return Request({"type": "http", "method": "GET", "headers": list(headers)})


def test_status_minimal_by_default_detailed_with_token(monkeypatch):
    server = _load_server_module()
    monkeypatch.setattr(server, "MODEL", object())
    monkeypatch.setattr(server, "MODEL_ERROR", "RuntimeError: boom at /private/path")
    monkeypatch.setattr(server, "CKPT", "/private/machine/dir/model.ckpt")
    monkeypatch.setattr(server, "PROVENANCE", {"checkpoint_sha256": "ab12"})
    monkeypatch.setenv("WT3D_STATUS_TOKEN", "sekrit")

    public = server.status(_request())
    assert "log" not in public and "provenance" not in public
    assert "model_error_detail" not in public
    assert "/private/" not in str(public)  # no paths, no raw error text
    assert public["model_error"] == "model failed to load"

    detailed = server.status(_request([(b"x-wt3d-token", b"sekrit")]))
    assert detailed["provenance"] == {
        "checkpoint": "model.ckpt", "checkpoint_sha256": "ab12"}
    assert detailed["model_error_detail"].startswith("RuntimeError")
    assert "log" in detailed

    wrong = server.status(_request([(b"x-wt3d-token", b"nope")]))
    assert "provenance" not in wrong


def test_health_response_is_minimal():
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}


def test_checkpoint_label_is_basename_only(monkeypatch):
    server = _load_server_module()
    monkeypatch.setattr(server, "CKPT", "/some/machine/dir/model.ckpt")
    assert server._checkpoint_label() == "model.ckpt"
    assert server._public_provenance()["checkpoint"] == "model.ckpt"


# ----------------------------------------------------------------- F10

def test_pickle_trusted_only_is_documented():
    text = (ROOT / "mvtracker_adapter.py").read_text()
    assert "TRUSTED INPUT ONLY" in text
    assert "never load a .pkl" in text
