"""FastAPI tests for splat2world: /health plus real parser and planner endpoints."""

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault(
    "SPLAT2WORLD_ALLOWED_ROOTS",
    os.pathsep.join(["/", str(Path(__file__).resolve().parents[1])]),
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "splat2world"


def test_ply_header_real_parser(tmp_path):
    ply = tmp_path / "mesh.ply"
    ply.write_bytes(
        b"ply\nformat binary_little_endian 1.0\n"
        b"element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        + b"\x00" * (3 * 12 + 5)
    )
    response = client.get("/ply/header", params={"path": str(ply)})
    assert response.status_code == 200
    header = response.json()["header"]
    assert header["vertex"] == 3
    assert header["face"] == 1


def test_ply_header_missing_file_404():
    response = client.get("/ply/header", params={"path": "/nonexistent/nope.ply"})
    assert response.status_code == 404


def test_output_paths_real_planner():
    response = client.get(
        "/plan/output-paths",
        params={
            "input_path": "/data/capture",
            "output_dir": "/data/out",
            "work_dir": "/data/work",
            "nerficg_dir": "/data/nerficg",
        },
    )
    assert response.status_code == 200
    paths = response.json()["output_paths"]
    assert paths, "planner returned no output paths"
    assert all("/data/out" in value or "/data/work" in value for value in paths.values())


def test_filesystem_endpoints_fail_closed_without_roots(monkeypatch):
    monkeypatch.delenv("SPLAT2WORLD_ALLOWED_ROOTS", raising=False)
    response = client.get("/ply/header", params={"path": "/data/mesh.ply"})
    assert response.status_code == 403
    response = client.get(
        "/plan/output-paths",
        params={
            "input_path": "/data/capture",
            "output_dir": "/data/out",
            "work_dir": "/data/work",
            "nerficg_dir": "/data/nerficg",
        },
    )
    assert response.status_code == 403


def test_output_paths_outside_roots_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("SPLAT2WORLD_ALLOWED_ROOTS", str(tmp_path))
    response = client.get(
        "/plan/output-paths",
        params={
            "input_path": "/data/capture",
            "output_dir": "/data/out",
            "work_dir": "/data/work",
            "nerficg_dir": "/data/nerficg",
        },
    )
    assert response.status_code == 403
