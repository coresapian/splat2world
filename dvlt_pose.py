"""DVLT pose source for the splat2world pipeline (orchestrator.py).

Three subcommands, one per orchestrator stage:

  infer        Run NVIDIA's DVLT model (K loop steps) on a folder of
               images and save the predicted cameras, depths and world
               points to one .npz file. DVLT is imported from a checkout
               given with --dvlt-src (its src/ layout) or from the
               configured Python's installed dvlt package. The decode
               memory fix from the phase-2 test is passed as a plain
               constructor setting (decode_chunk_size), so an unpatched
               upstream checkout works: with the upstream default (None)
               the ray/depth decoders run on all frames at once and a
               153-frame scene exhausts a 16 GB card in the decode head.

  build-input  Turn the .npz into the refinement input model: a COLMAP
               text model holding DVLT's poses on the original frames
               behind ONE shared SIMPLE_RADIAL camera whose focal length
               is DVLT's median predicted focal, whose principal point
               is the image centre (NOT DVLT's predicted principal
               point: the Keystone refinement work found DVLT's
               predicted principal point is the part that must not be
               trusted), and whose distortion starts at k=0. Focal
               length and distortion are coupled, so the distortion is
               estimated jointly with the focal length by the refinement
               stage instead of being borrowed from another model.
               Image ids and names come from the COLMAP database the
               feature extractor wrote, and the database's own camera is
               rewritten to the same prescribed camera, so the model and
               the database agree. DVLT's dense points are NOT carried
               over: they have no multi-view observation tracks, so the
               refinement re-triangulates its own points from feature
               matches.

  refine       The Keystone-form refinement recipe, driven with the
               COLMAP command line tools: five rounds of full
               re-triangulation at the current cameras (the
               triangulator's internal bundle adjustment disabled, so
               each round's adjustment is the explicit one) followed by
               a global bundle adjustment that refines the poses, the
               points, and the shared focal length, principal point and
               distortion jointly. Between rounds, tracks are filtered
               on a halving reprojection-error schedule (16, 8, 4, 4, 4
               pixels, minimum triangulation angle 1.5 degrees). A final
               re-triangulation at the refined cameras produces the
               output model: those triangulated points, not DVLT's, are
               what the trainer starts from.

The orchestrator's undistortion, training and TSDF stages consume the
refined model exactly as they consume a COLMAP mapper model today.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
# The released DVLT checkpoint is valid for K in [8, 16] loop steps.
DVLT_IMG_SIZE = 504
DVLT_PATCH_SIZE = 14
# Keystone halving filter schedule, one entry per refinement round.
FILTER_SCHEDULE = (16.0, 8.0, 4.0, 4.0, 4.0)
FILTER_MIN_TRI_ANGLE = 1.5


# ---------------------------------------------------------------------------
# infer
# ---------------------------------------------------------------------------


def run_infer(args: argparse.Namespace) -> int:
    if not 8 <= args.k <= 16:
        raise SystemExit(f"--k must be between 8 and 16, got {args.k}")
    if args.decode_chunk_size <= 0:
        raise SystemExit(
            f"--decode-chunk-size must be positive, got {args.decode_chunk_size}"
        )
    import glob
    import os
    import resource
    import time

    import numpy as np
    import torch
    from PIL import Image

    if args.dvlt_src is not None:
        # A checkout's src/ goes first on sys.path so the DVLT code that
        # runs is the checkout's, even when the Python has a different
        # dvlt installed.
        sys.path.insert(0, str(args.dvlt_src))
    import dvlt as dvlt_pkg

    print(f"dvlt package: {dvlt_pkg.__file__}", flush=True)
    files = sorted(
        p
        for p in glob.glob(os.path.join(str(args.images), "*"))
        if os.path.splitext(p)[1].lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise SystemExit(f"no images found in {args.images}")
    print(f"frames={len(files)} K={args.k}", flush=True)

    from accelerate import Accelerator
    from dvlt.model.dvlt.model import DVLT
    from dvlt.util.preprocess import preprocess_images

    t0 = time.time()
    acc = Accelerator(mixed_precision="bf16")
    model = DVLT(
        img_size=DVLT_IMG_SIZE, decode_chunk_size=args.decode_chunk_size
    )
    model.load_pretrained(str(args.weights), strict=True)
    # K knob: inference_steps on the inner recurrent model.
    model.model.inference_steps = args.k
    print("inference_steps now:", model.model.inference_steps, flush=True)
    model.setup_test(acc)
    frames = []
    for f in files:
        with Image.open(f) as im:
            im.load()
            frames.append(im.copy())
    batch = preprocess_images(
        frames, img_size=DVLT_IMG_SIZE, patch_size=DVLT_PATCH_SIZE,
        device=acc.device,
    )
    print("batch images shape:", tuple(batch["images"].shape), flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    with torch.no_grad(), acc.autocast():
        preds = model.predict(batch, acc)
    torch.cuda.synchronize()
    t2 = time.time()
    cams = preds["cameras"][0]
    extr = np.asarray(
        cams.camera_to_worlds.detach().cpu()
        if torch.is_tensor(cams.camera_to_worlds)
        else cams.camera_to_worlds
    )
    intr = np.asarray(
        cams.get_intrinsics_matrices().detach().cpu()
        if torch.is_tensor(cams.get_intrinsics_matrices())
        else cams.get_intrinsics_matrices()
    )
    depths = preds["depths"][0].detach().cpu().numpy()
    conf = (
        preds["depths_conf"][0].detach().cpu().numpy()
        if "depths_conf" in preds and preds["depths_conf"] is not None
        else np.zeros_like(depths)
    )
    wp = (
        preds["world_points"][0].detach().cpu().numpy()
        if "world_points" in preds
        else None
    )
    meta = dict(
        files=[os.path.basename(f) for f in files],
        K=args.k,
        load_s=t1 - t0,
        predict_s=t2 - t1,
        peak_alloc_MiB=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        proc_HW=list(depths.shape[1:]),
        host_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
    )
    np.savez_compressed(
        str(args.out),
        extrinsics_c2w=extr,
        intrinsics=intr,
        depths=depths,
        depth_conf=conf,
        world_points=wp if wp is not None else np.zeros((1,)),
        meta=json.dumps(meta),
    )
    print(json.dumps(meta, indent=1), flush=True)
    print("saved", args.out, flush=True)
    return 0


# ---------------------------------------------------------------------------
# build-input
# ---------------------------------------------------------------------------


def rescale_intrinsics(intr, width, height):
    """DVLT intrinsics at preprocessed resolution -> full resolution.

    DVLT predicts intrinsics for its 504-pixel preprocessed images
    (resize so the long side is 504, then centre-crop to a multiple of
    the 14-pixel patch). fx/fy scale by the resize factor; cx scales
    from the crop's left offset; cy from the crop's top offset. Returns
    (fxs, fys, cxs, cys) arrays, one entry per frame, at full
    resolution. Pure arithmetic: this is the part of the converter the
    unit tests pin.
    """
    import numpy as np

    scale = DVLT_IMG_SIZE / max(height, width)
    new_h, new_w = int(round(height * scale)), int(round(width * scale))
    crop_h = (new_h // DVLT_PATCH_SIZE) * DVLT_PATCH_SIZE
    crop_w = (new_w // DVLT_PATCH_SIZE) * DVLT_PATCH_SIZE
    top, left = (new_h - crop_h) // 2, (new_w - crop_w) // 2
    fxs = intr[:, 0, 0] / scale
    fys = intr[:, 1, 1] / scale
    cxs = (intr[:, 0, 2] + left) / scale
    cys = (intr[:, 1, 2] + top) / scale
    return fxs, fys, cxs, cys


def run_build_input(args: argparse.Namespace) -> int:
    import numpy as np
    import pycolmap
    from PIL import Image
    from scipy.spatial.transform import Rotation

    d = np.load(str(args.npz), allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    files = meta["files"]
    if not files:
        raise SystemExit("DVLT output contains no frame names")
    extr = d["extrinsics_c2w"]
    intr = d["intrinsics"]
    with Image.open(Path(args.images) / files[0]) as first:
        width, height = first.size
    fxs, fys, _cxs, _cys = rescale_intrinsics(intr, width, height)
    focal = float(np.median(fxs))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    print(
        f"shared SIMPLE_RADIAL: focal (median fx) {focal:.2f} "
        f"(fy median {float(np.median(fys)):.2f}), principal point at "
        f"image centre ({cx}, {cy}), k=0",
        flush=True,
    )

    poses = {}
    for i, name in enumerate(files):
        R = extr[i, :3, :3]
        C = extr[i, :3, 3]
        Rw = R.T
        tw = -Rw @ C
        poses[name] = (Rw, tw)

    db = pycolmap.Database.open(str(args.database))
    try:
        db_images = db.read_all_images()
        # The database camera becomes the prescribed camera, so the model
        # written below and the database the triangulator reads agree.
        cameras = db.read_all_cameras()
        if len(cameras) != 1:
            raise SystemExit(
                f"expected exactly one camera in the database, "
                f"found {len(cameras)}"
            )
        camera = cameras[0]
        camera.model = pycolmap.CameraModelId.SIMPLE_RADIAL
        camera.width, camera.height = width, height
        camera.params = [focal, cx, cy, 0.0]
        db.update_camera(camera)
    finally:
        db.close()
    print(f"database images: {len(db_images)}, DVLT poses: {len(poses)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for dimg in db_images:
        name = dimg.name
        if name not in poses:
            raise SystemExit(f"{name} not in DVLT output")
        Rw, tw = poses[name]
        q = Rotation.from_matrix(Rw).as_quat()  # xyzw
        qw, qx, qy, qz = q[3], q[0], q[1], q[2]
        lines.append(
            f"{dimg.image_id} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} "
            f"{tw[0]:.12f} {tw[1]:.12f} {tw[2]:.12f} {camera.camera_id} "
            f"{name}\n\n"
        )
    with open(out / "cameras.txt", "w") as f:
        f.write(
            "# Camera list with one line of data per camera:\n"
            "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
            f"{camera.camera_id} SIMPLE_RADIAL {width} {height} "
            f"{focal:.6f} {cx:.6f} {cy:.6f} 0.000000\n"
        )
    with open(out / "images.txt", "w") as f:
        f.write(
            "# Image list with two lines of data per image:\n"
            "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
            "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        )
        f.writelines(lines)
    with open(out / "points3D.txt", "w") as f:
        f.write(
            "# 3D point list with one line of data per point:\n"
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"
        )
    print(f"wrote text model with {len(lines)} images to {out}")
    return 0


# ---------------------------------------------------------------------------
# refine
# ---------------------------------------------------------------------------


def _run(command: list[str]) -> None:
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(
            f"command failed with exit code {result.returncode}: "
            + " ".join(command)
        )


def _clear_dir(path: Path) -> None:
    if path.exists():
        for entry in path.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    else:
        path.mkdir(parents=True)


def run_refine(args: argparse.Namespace) -> int:
    colmap = str(args.colmap_bin)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    current = str(args.input_model)
    rounds = len(FILTER_SCHEDULE)
    for r in range(1, rounds + 1):
        threshold = FILTER_SCHEDULE[r - 1]
        tri = work / f"tri_{r}"
        ba = work / f"ba_{r}"
        _clear_dir(tri)
        _clear_dir(ba)
        print(
            f"--- round {r}/{rounds}: filter_max_reproj_error={threshold} ---",
            flush=True,
        )
        _run(
            [
                colmap, "point_triangulator",
                "--database_path", str(args.database),
                "--image_path", str(args.images),
                "--input_path", current,
                "--output_path", str(tri),
                "--clear_points", "1",
                "--Mapper.ba_refine_focal_length", "0",
                "--Mapper.ba_refine_principal_point", "0",
                "--Mapper.ba_refine_extra_params", "0",
                "--Mapper.ba_refine_sensor_from_rig", "0",
                "--Mapper.filter_max_reproj_error", str(threshold),
                "--Mapper.filter_min_tri_angle", str(FILTER_MIN_TRI_ANGLE),
            ]
        )
        _run(
            [
                colmap, "bundle_adjuster",
                "--input_path", str(tri),
                "--output_path", str(ba),
                "--BundleAdjustment.refine_focal_length", "1",
                "--BundleAdjustment.refine_principal_point", "1",
                "--BundleAdjustment.refine_extra_params", "1",
            ]
        )
        current = str(ba)
    out = Path(args.output_model)
    _clear_dir(out)
    print("--- final re-triangulation at refined cameras ---", flush=True)
    _run(
        [
            colmap, "point_triangulator",
            "--database_path", str(args.database),
            "--image_path", str(args.images),
            "--input_path", current,
            "--output_path", str(out),
            "--clear_points", "1",
            "--Mapper.ba_refine_focal_length", "0",
            "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", "0",
            "--Mapper.ba_refine_sensor_from_rig", "0",
            "--Mapper.filter_max_reproj_error", str(FILTER_SCHEDULE[-1]),
            "--Mapper.filter_min_tri_angle", str(FILTER_MIN_TRI_ANGLE),
        ]
    )
    print(f"refined model written to {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dvlt_pose",
        description="DVLT pose source stages for the splat2world pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("infer", help="run DVLT on a folder of images")
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--decode-chunk-size", type=int, default=16)
    p.add_argument("--dvlt-src", type=Path, default=None)
    p.set_defaults(func=run_infer)

    p = sub.add_parser(
        "build-input", help="write the refinement input model from an .npz"
    )
    p.add_argument("--npz", required=True, type=Path)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--database", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(func=run_build_input)

    p = sub.add_parser(
        "refine", help="Keystone-form refinement of the input model"
    )
    p.add_argument("--database", required=True, type=Path)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--input-model", required=True, type=Path)
    p.add_argument("--output-model", required=True, type=Path)
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--colmap-bin", default="colmap")
    p.set_defaults(func=run_refine)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
