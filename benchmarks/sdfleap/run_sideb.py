#!/usr/bin/env python3
"""Side B: splat2world path on the SDFleap Skoltech3D dragon scan.

Uses the Mac repo's orchestrator stage builders exactly as the prior
live runs did (see run_tsdf_full.py pattern):
  build_train_command (NeRFICG adapter train.py, FasterGS, 30000 iters)
  build_tsdf_command (repo tsdf_mesh.py, scale 0.5, opacity 0.5, voxel 0.0)
  export copy + clean_mesh_file (orchestrator Phase 7 cleanup defaults)

Recorded substitutions, both layout-only:
  1. work/scene_undistorted is a symlink to the SDFleap scan directory:
     its images are already undistorted PINHOLE with sparse/0 poses, so
     the COLMAP image_undistorter stage has nothing to do. Same images,
     same poses for both sides.
  2. --nerficg-dir points at the ai-gpu adapter directory (train.py that
     translates the orchestrator's short config to this machine's
     NeRFICG clone), with REAL_NERFICG patched to the nvme-staged clone.
"""
import json, shutil, sys, time
from pathlib import Path

BASE = Path("/home/data/nvme1/sdfleap-bench")
REPO = BASE / "sideb" / "repo-mac"
sys.path.insert(0, str(REPO))
import orchestrator as orch

SCAN = BASE / "SDFleap" / "data" / "skoltech3d" / "scans" / "dragon"
WORK = BASE / "sideb" / "work"
OUT = BASE / "sideb" / "out"
PY = str(BASE / "miniforge3" / "envs" / "fgsbench" / "bin" / "python")

cfg = orch.Config(
    input_path=SCAN / "images",
    output_dir=OUT,
    work_dir=WORK,
    nerficg_dir=BASE / "sideb" / "adapter",
    python_bin=PY,
    tsdf_script=REPO / "tsdf_mesh.py",
)
assert cfg.iterations == 30000, cfg.iterations
assert cfg.image_scale_factor == 0.5

WORK.mkdir(parents=True, exist_ok=True)
und = orch.undistorted_dir(cfg)
if not und.exists():
    und.symlink_to(SCAN, target_is_directory=True)

cfg_path = orch.fastergs_config_path(cfg)
cfg_path.write_text(orch.fastergs_config_text(cfg))
print("[sideb] config:", cfg_path, flush=True)
print(cfg_path.read_text(), flush=True)

durations = {}
train_cmd = orch.build_train_command(cfg)
print("[sideb] train command:", " ".join(train_cmd), "cwd=", cfg.nerficg_dir, flush=True)
t0 = time.perf_counter()
durations["fastergs_train"] = orch._run("training", train_cmd, cwd=cfg.nerficg_dir) if "_run" in dir(orch) else None
if durations["fastergs_train"] is None:
    import subprocess
    s = time.perf_counter(); r = subprocess.run(train_cmd, cwd=cfg.nerficg_dir)
    durations["fastergs_train"] = time.perf_counter() - s
    if r.returncode != 0: raise SystemExit(f"training failed rc={r.returncode}")

splat = orch.splat_path(cfg)
assert splat.is_file(), splat
print("[sideb] splat:", splat, flush=True)

tsdf_cmd = orch.build_tsdf_command(cfg)
print("[sideb] tsdf command:", " ".join(tsdf_cmd), flush=True)
import subprocess
s = time.perf_counter(); r = subprocess.run(tsdf_cmd)
durations["tsdf_mesh"] = time.perf_counter() - s
if r.returncode != 0: raise SystemExit(f"tsdf failed rc={r.returncode}")

mesh_src = orch.tsdf_mesh_path(cfg)
v_raw, f_raw = orch.read_ply_counts(mesh_src)
target = orch.mesh_out_path(cfg)
target.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(mesh_src, target)
s = time.perf_counter()
cleanup = orch.clean_mesh_file(target, cfg)
durations["mesh_cleanup"] = time.perf_counter() - s
v_out, f_out = orch.read_ply_counts(target)
record = {"durations_seconds": durations, "mesh_raw_counts": {"vertices": v_raw, "faces": f_raw},
          "mesh_cleanup": cleanup, "mesh_exported": str(target),
          "mesh_exported_counts": {"vertices": v_out, "faces": f_out},
          "splat": str(splat), "wall_seconds_total": time.perf_counter() - t0}
(BASE / "sideb" / "sideb-record.json").write_text(json.dumps(record, indent=2) + "\n")
print("[sideb] DONE", json.dumps(record), flush=True)
