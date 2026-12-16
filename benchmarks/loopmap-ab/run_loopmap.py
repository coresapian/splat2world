#!/usr/bin/env python
"""LoopMap A/B test - the one inference run, as briefed.

Memory-efficient mode WITH host offload (MemoryEfficientInference with
host_offload_above_patches=0, the exact schedule loopmap-benchmark-memory
--offload uses), adaptive stopping on (LoopMapper.loop default).
Mirrors loopmap-infer's loading and NPZ saving exactly, plus metrics.
No TF32 overrides: torch defaults, same as loopmap-infer.
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from loopmap.inference import LoopMapper, load_images
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from loopmap.utils.export import point_cloud, write_ply

CKPT = Path("/home/data/nvme1/loopmap-ab/loopmap_ckpt/model.safetensors")
IMAGES_DIR = Path("/home/data/nvme1/loopmap-ab/frames153")
OUT = Path("/home/data/nvme1/loopmap-ab/run/scene.npz")
PLY = Path("/home/data/nvme1/loopmap-ab/run/scene.ply")
METRICS = Path("/home/data/nvme1/loopmap-ab/run/run-metrics.json")


def main():
    t0 = time.time()
    paths = sorted(p for p in IMAGES_DIR.iterdir() if p.is_file())
    print(f"frames: {len(paths)}", flush=True)
    images = load_images(paths, long_side=512, resize_policy="strict")
    print(f"loaded tensor: {tuple(images.shape)}", flush=True)

    mapper = LoopMapper.from_checkpoint(CKPT, device="cuda")
    mapper.model.memory_efficient_inference = MemoryEfficientInference(
        host_offload_above_patches=0
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_load = time.time()
    print(f"checkpoint loaded in {t_load - t0:.1f}s", flush=True)

    result = mapper.loop(images)
    torch.cuda.synchronize()
    t_loop = time.time()
    primary = result.primary
    print(
        f"K_stop={result.stop_step} stopped={result.stopped} "
        f"executed_steps={result.executed_steps} signals={result.signals}",
        flush=True,
    )

    arrays = primary.to_numpy()
    image_array = images.numpy()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        images=image_array,
        frames=np.array([p.name for p in paths]),
        **arrays,
    )
    points, colors = point_cloud(arrays["points"], image_array)
    write_ply(PLY, points, colors)
    t_end = time.time()

    metrics = {
        "frames": len(paths),
        "input_tensor_shape": list(images.shape),
        "wall_seconds_total": round(t_end - t0, 2),
        "wall_seconds_load": round(t_load - t0, 2),
        "wall_seconds_loop": round(t_loop - t_load, 2),
        "k_stop": result.stop_step,
        "stopped": result.stopped,
        "executed_steps": result.executed_steps,
        "signals": result.signals,
        "refinement_steps_primary": primary.refinement_steps,
        "torch_peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        "torch_peak_gpu_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576, 1),
        "peak_host_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "points_in_primary": int(len(arrays["points"])),
        "npz": str(OUT),
        "ply_points": int(len(points)),
    }
    METRICS.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    print("RUN_LOOPMAP_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
