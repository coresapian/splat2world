#!/usr/bin/env python3
"""Side B (Barn), TSDF leg only: training already completed (final.ply exists).
Same commands as run_sideb_barn.py from the splat onward. The first attempt
failed before starting because the harness shell did not have the fgsbench
env bin on PATH, so torch's JIT loader could not find ninja; this rerun is
launched with the env bin on PATH and TORCH_CUDA_ARCH_LIST=8.9, the same
pin the dragon TSDF leg needed."""
import json, shutil, subprocess, sys, time
from pathlib import Path
BASE = Path("/home/data/nvme1/sdfleap-bench")
REPO = BASE / "sideb" / "repo-mac"
sys.path.insert(0, str(REPO))
import orchestrator as orch
SCAN = BASE / "SDFleap" / "data" / "tnt" / "Barn"
WORK = BASE / "sideb" / "work-barn"; OUT = BASE / "sideb" / "out-barn"
PY = str(BASE / "miniforge3" / "envs" / "fgsbench" / "bin" / "python")
cfg = orch.Config(input_path=SCAN / "images", output_dir=OUT, work_dir=WORK,
                  nerficg_dir=BASE / "sideb" / "adapter", python_bin=PY,
                  tsdf_script=REPO / "tsdf_mesh.py")
splat = orch.splat_path(cfg)
assert splat.is_file(), splat
durations = {}
tsdf_cmd = orch.build_tsdf_command(cfg)
print("[sideb-barn-tsdf] command:", " ".join(tsdf_cmd), flush=True)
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
          "mesh_exported_counts": {"vertices": v_out, "faces": f_out}, "splat": str(splat)}
(BASE / "sideb" / "sideb-barn-tsdf-record.json").write_text(json.dumps(record, indent=2) + "\n")
print("[sideb-barn-tsdf] DONE", json.dumps(record), flush=True)
