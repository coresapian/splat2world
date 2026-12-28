"""FastAPI surface for splat2world.

Exposes the cheap, read-only operations of the pipeline over HTTP:
run validation (validate.validate_run), PLY and GLB header parsing
(validate.parse_ply_header / validate.parse_glb_mesh_counts), and
pipeline output-path planning (orchestrator.output_paths on a Config).
No endpoint starts a pipeline run; training, COLMAP, and the TSDF stage
stay command-line only.

Security: this server fails closed. Set
``SPLAT2WORLD_ALLOWED_ROOTS`` to a path-separator-delimited list of
allowed directories (e.g. ``/data/runs:/srv/outputs``). When the
variable is unset or empty, every filesystem-inspecting endpoint
rejects the request with HTTP 403. When it is set, all endpoints,
including output-path planning, reject paths resolving outside those
roots with HTTP 403. Error responses are generic: they never echo
filesystem paths or operating-system error text back to the caller.

Run with:  uvicorn api:app --host 127.0.0.1 --port 8000
Requires the `api` extra:  pip install "splat2world[api]"
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

import orchestrator
import validate

app = FastAPI(title="splat2world", version="0.1.0")


def _allowed_roots() -> list[Path]:
    raw = os.environ.get("SPLAT2WORLD_ALLOWED_ROOTS", "").strip()
    if not raw:
        return []
    roots: list[Path] = []
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if entry:
            roots.append(Path(entry).expanduser().resolve())
    return roots


def _resolve_checked_path(raw: str, label: str = "path") -> Path:
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail=f"invalid {label}")
    try:
        candidate = Path(raw)
        resolved = candidate.resolve()
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"invalid {label}") from None
    roots = _allowed_roots()
    if not roots:
        raise HTTPException(
            status_code=403,
            detail="filesystem access is not configured on this server",
        )
    if not any(resolved.is_relative_to(root) for root in roots):
        raise HTTPException(
            status_code=403,
            detail=f"{label} is outside the allowed area",
        )
    return resolved


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "splat2world", "version": "0.1.0"}


@app.get("/ply/header")
def ply_header(path: str = Query(..., description="Path to a PLY file on the server")) -> dict:
    target = _resolve_checked_path(path, "path")
    try:
        is_file = target.is_file()
    except OSError as error:
        raise HTTPException(status_code=403, detail="cannot access file") from None
    if not is_file:
        raise HTTPException(status_code=404, detail="no such file")
    header = validate.parse_ply_header(target)
    if header is None:
        raise HTTPException(status_code=422, detail="could not parse a PLY header")
    return {"path": str(target), "header": header}


@app.get("/glb/counts")
def glb_counts(path: str = Query(..., description="Path to a GLB file on the server")) -> dict:
    target = _resolve_checked_path(path, "path")
    try:
        is_file = target.is_file()
    except OSError as error:
        raise HTTPException(status_code=403, detail="cannot access file") from None
    if not is_file:
        raise HTTPException(status_code=404, detail="no such file")
    counts = validate.parse_glb_mesh_counts(target)
    if counts is None:
        raise HTTPException(status_code=422, detail="could not parse GLB mesh counts")
    return {"path": str(target), "counts": counts}


@app.get("/validate")
def validate_run(output_dir: str, work_dir: str | None = None) -> dict:
    target = _resolve_checked_path(output_dir, "output_dir")
    resolved_work = (
        _resolve_checked_path(work_dir, "work_dir") if work_dir else None
    )
    try:
        is_dir = target.is_dir()
    except OSError as error:
        raise HTTPException(status_code=403, detail="cannot access directory") from None
    if not is_dir:
        raise HTTPException(status_code=404, detail="no such directory")
    auto_work = True
    if resolved_work is None:
        roots = _allowed_roots()
        candidate = validate._default_work_dir(target).resolve()
        auto_work = any(candidate.is_relative_to(root) for root in roots)
    report = validate.validate_run(target, resolved_work, auto_work_dir=auto_work)
    return {
        "output_dir": report.output_dir,
        "verdict": report.verdict,
        "exit_code": report.exit_code(),
        "checks": [asdict(check) for check in report.checks],
    }


@app.get("/plan/output-paths")
def output_paths(
    input_path: str,
    output_dir: str,
    work_dir: str,
    nerficg_dir: str,
) -> dict:
    checked = {
        label: _resolve_checked_path(val, label)
        for label, val in (
            ("input_path", input_path),
            ("output_dir", output_dir),
            ("work_dir", work_dir),
            ("nerficg_dir", nerficg_dir),
        )
    }
    try:
        cfg = orchestrator.Config(**checked)
    except ValueError:
        raise HTTPException(status_code=422, detail="invalid configuration") from None
    planned = orchestrator.output_paths(cfg)
    roots = _allowed_roots()
    for value in planned.values():
        resolved = Path(value).resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            raise HTTPException(status_code=403, detail="planned output path is outside the allowed area")
    return {"output_paths": planned}
