"""FastAPI surface for splat2world.

Exposes the cheap, read-only operations of the pipeline over HTTP:
run validation (validate.validate_run), PLY and GLB header parsing
(validate.parse_ply_header / validate.parse_glb_mesh_counts), and
pipeline output-path planning (orchestrator.output_paths on a Config).
No endpoint starts a pipeline run; training, COLMAP, and the TSDF stage
stay command-line only.

Run with:  uvicorn api:app --host 127.0.0.1 --port 8000
Requires the `api` extra:  pip install "splat2world[api]"
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

import orchestrator
import validate

app = FastAPI(title="splat2world", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "splat2world", "version": "0.1.0"}


@app.get("/ply/header")
def ply_header(path: str = Query(..., description="Path to a PLY file on the server")) -> dict:
    target = Path(path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"no such file: {path}")
    header = validate.parse_ply_header(target)
    if header is None:
        raise HTTPException(status_code=422, detail=f"could not parse a PLY header from: {path}")
    return {"path": str(target), "header": header}


@app.get("/glb/counts")
def glb_counts(path: str = Query(..., description="Path to a GLB file on the server")) -> dict:
    target = Path(path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"no such file: {path}")
    counts = validate.parse_glb_mesh_counts(target)
    if counts is None:
        raise HTTPException(status_code=422, detail=f"could not parse GLB mesh counts from: {path}")
    return {"path": str(target), "counts": counts}


@app.get("/validate")
def validate_run(output_dir: str, work_dir: str | None = None) -> dict:
    target = Path(output_dir)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"no such directory: {output_dir}")
    report = validate.validate_run(target, Path(work_dir) if work_dir else None)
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
    cfg = orchestrator.Config(
        input_path=Path(input_path),
        output_dir=Path(output_dir),
        work_dir=Path(work_dir),
        nerficg_dir=Path(nerficg_dir),
    )
    return {"output_paths": orchestrator.output_paths(cfg)}
