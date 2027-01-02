"""Feed-forward front-end adapter for WorldMirror 3 and Delta3R outputs.

Both models save a common output format: ``pointcloud.ply``,
``cameras.npz`` (OpenCV camera-to-world poses and intrinsics),
``predictions.npz`` or per-frame ``frames/*.npz`` files (image, depth,
confidence), and ``metadata.json`` naming the model and mode. This
adapter turns one such output directory into the COLMAP scene layout
the rest of the pipeline consumes:

    <output>/images/<frame>.png
    <output>/sparse/0/cameras.txt    PINHOLE, one camera per frame
    <output>/sparse/0/images.txt     world-to-camera poses, no tracks
    <output>/sparse/0/points3D.txt   dense points (all of them), no tracks
    <output>/front_end.json          counts, camera and depth statistics
    <output>/renders/camera-{first,mid,last}.png

The dense points carry no multi-view observation tracks, so the
points3D track lists are empty and the reprojection error field is
0.0. Scale is monocular: the model output has no metric scale, and
the front-end record states that instead of inventing one.

House rule, same as orchestrator.py: no fallbacks. A missing input
file, a malformed array, or a frame count mismatch raises immediately
and names the problem. Nothing is substituted or skipped.

This module is NumPy only, matching the package core dependency.
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

# No point cap by default: every dense point is written to
# points3D.txt (100 percent quality, lossless). An explicit
# max_points is an opt-in diagnostic thinning only, and the
# front-end record labels it as such with the counts.
DEFAULT_MAX_POINTS = None
RENDER_INDICES = ("first", "mid", "last")


# ---------------------------------------------------------------------------
# Input reading
# ---------------------------------------------------------------------------


def read_pointcloud_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a binary little-endian XYZ + RGB point cloud PLY.

    Returns (xyz float64 (N, 3), rgb uint8 (N, 3)). Raises ValueError
    on any header or body mismatch instead of guessing a layout.
    """
    raw = path.read_bytes()
    marker = b"end_header\n"
    header_end = raw.find(marker)
    if header_end < 0:
        raise ValueError(f"PLY header has no end_header line: {path}")
    header = raw[:header_end].decode("ascii")
    lines = [line.strip() for line in header.splitlines() if line.strip()]
    if not lines or lines[0] != "ply":
        raise ValueError(f"not a PLY file: {path}")
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"PLY is not binary_little_endian 1.0: {path}")
    count = None
    properties: list[str] = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) == 3 and parts[:2] == ["element", "vertex"]:
            count = int(parts[2])
        elif len(parts) == 3 and parts[0] == "property":
            properties.append(f"{parts[1]} {parts[2]}")
    expected = [
        "float x", "float y", "float z",
        "uchar red", "uchar green", "uchar blue",
    ]
    if count is None or properties != expected:
        raise ValueError(
            f"PLY vertex layout is not float xyz + uchar rgb: {path} "
            f"(count={count}, properties={properties})"
        )
    body = raw[header_end + len(marker):]
    record = np.dtype(
        [("xyz", "<f4", (3,)), ("rgb", "u1", (3,))]
    )
    if len(body) != count * record.itemsize:
        raise ValueError(
            f"PLY body is {len(body)} bytes, expected "
            f"{count * record.itemsize} for {count} vertices: {path}"
        )
    rows = np.frombuffer(body, dtype=record, count=count)
    return rows["xyz"].astype(np.float64), rows["rgb"].copy()


def _require(path: Path, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def load_output_dir(input_dir: Path) -> dict:
    """Load one model output directory and validate its consistency."""
    input_dir = Path(input_dir)
    metadata = json.loads(
        _require(input_dir / "metadata.json", "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    cameras = np.load(_require(input_dir / "cameras.npz", "cameras.npz"))
    for key in ("c2w", "intrinsics", "image_names", "image_size"):
        if key not in cameras.files:
            raise ValueError(f"cameras.npz has no {key!r} array: {input_dir}")
    c2w = np.asarray(cameras["c2w"], dtype=np.float64)
    intrinsics = np.asarray(cameras["intrinsics"], dtype=np.float64)
    image_names = [str(name) for name in cameras["image_names"]]
    image_size = np.asarray(cameras["image_size"], dtype=np.int64)
    frames = len(image_names)
    if c2w.shape != (frames, 4, 4):
        raise ValueError(f"c2w shape {c2w.shape} does not match {frames} frames")
    if intrinsics.shape != (frames, 3, 3):
        raise ValueError(
            f"intrinsics shape {intrinsics.shape} does not match {frames} frames"
        )
    if image_size.shape != (frames, 2):
        raise ValueError(
            f"image_size shape {image_size.shape} does not match {frames} frames"
        )
    if metadata.get("pose_convention") != "OpenCV c2w":
        raise ValueError(
            "pose_convention must be 'OpenCV c2w', got "
            f"{metadata.get('pose_convention')!r}"
        )

    images = depth = conf = None
    predictions_path = input_dir / "predictions.npz"
    if predictions_path.is_file():
        predictions = np.load(predictions_path)
        for key in ("image", "depth", "conf"):
            if key not in predictions.files:
                raise ValueError(f"predictions.npz has no {key!r} array")
        images = np.asarray(predictions["image"])
        depth = np.asarray(predictions["depth"], dtype=np.float64)
        conf = np.asarray(predictions["conf"], dtype=np.float64)
    else:
        frame_files = sorted((input_dir / "frames").glob("*.npz"))
        if len(frame_files) != frames:
            raise FileNotFoundError(
                "no predictions.npz and frames/ holds "
                f"{len(frame_files)} files for {frames} cameras: {input_dir}"
            )
        image_rows, depth_rows, conf_rows = [], [], []
        for frame_file in frame_files:
            frame = np.load(frame_file)
            image_rows.append(np.asarray(frame["image"]))
            depth_rows.append(np.asarray(frame["depth"], dtype=np.float64))
            conf_rows.append(np.asarray(frame["conf"], dtype=np.float64))
        images = np.stack(image_rows)
        depth = np.stack(depth_rows)
        conf = np.stack(conf_rows)
    height, width = int(image_size[0][1]), int(image_size[0][0])
    if images.shape != (frames, height, width, 3):
        raise ValueError(
            f"image shape {images.shape} does not match "
            f"{frames} frames of {width}x{height}"
        )
    if depth.shape != (frames, height, width) or conf.shape != depth.shape:
        raise ValueError(
            f"depth shape {depth.shape} and conf shape {conf.shape} do not "
            f"match {frames} frames of {width}x{height}"
        )
    xyz, rgb = read_pointcloud_ply(
        _require(input_dir / "pointcloud.ply", "pointcloud.ply")
    )
    return {
        "metadata": metadata,
        "c2w": c2w,
        "intrinsics": intrinsics,
        "image_names": image_names,
        "image_size": image_size,
        "images": images,
        "depth": depth,
        "conf": conf,
        "xyz": xyz,
        "rgb": rgb,
    }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix to quaternion in (qw, qx, qy, qz) order."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array([
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        ])
    else:
        axis = int(np.argmax(np.diag(rotation)))
        others = [i for i in range(3) if i != axis]
        scale = np.sqrt(
            1.0 + rotation[axis, axis]
            - rotation[others[0], others[0]]
            - rotation[others[1], others[1]]
        ) * 2.0
        quat = np.empty(4)
        quat[0] = (rotation[others[1], others[0]]
                   - rotation[others[0], others[1]]) / scale
        quat[axis + 1] = 0.25 * scale
        quat[others[0] + 1] = (
            rotation[others[0], axis] + rotation[axis, others[0]]
        ) / scale
        quat[others[1] + 1] = (
            rotation[others[1], axis] + rotation[axis, others[1]]
        ) / scale
    return quat / np.linalg.norm(quat)


def camera_metrics(c2w: np.ndarray) -> dict:
    """Camera centre path statistics for one trajectory."""
    centres = c2w[:, :3, 3]
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    extent = centres.max(axis=0) - centres.min(axis=0)
    return {
        "cameras": int(len(centres)),
        "path_length": float(steps.sum()) if len(steps) else 0.0,
        "step_median": float(np.median(steps)) if len(steps) else 0.0,
        "step_max": float(steps.max()) if len(steps) else 0.0,
        "centre_extent": [float(value) for value in extent],
        "centre_rms_radius": float(
            np.sqrt(np.mean(np.sum(
                (centres - centres.mean(axis=0)) ** 2, axis=1
            )))
        ),
    }


def align_centres(c2w: np.ndarray, reference_c2w: np.ndarray) -> dict:
    """Similarity-align camera centres to a reference trajectory.

    Umeyama alignment of the centre sets. Residuals are in reference
    units; the normalized median divides by the reference centre RMS
    radius so scenes of different scale compare directly.
    """
    source = c2w[:, :3, 3]
    target = reference_c2w[:, :3, 3]
    if len(source) != len(target):
        raise ValueError(
            f"reference has {len(target)} cameras, input has {len(source)}"
        )
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centred = source - source_mean
    target_centred = target - target_mean
    covariance = target_centred.T @ source_centred / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    variance = float(np.mean(np.sum(source_centred ** 2, axis=1)))
    scale = float(
        (singular[0] + singular[1] + sign * singular[2]) / variance
    )
    aligned = scale * (source_centred @ rotation.T) + target_mean
    residuals = np.linalg.norm(aligned - target, axis=1)
    rms_radius = float(
        np.sqrt(np.mean(np.sum(target_centred ** 2, axis=1)))
    )
    return {
        "scale": scale,
        "residual_median": float(np.median(residuals)),
        "residual_mean": float(residuals.mean()),
        "residual_max": float(residuals.max()),
        "residual_median_normalized": float(
            np.median(residuals) / rms_radius
        ),
        "reference_rms_radius": rms_radius,
    }


def _percentiles(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {
        "median": float(np.median(finite)),
        "p05": float(np.percentile(finite, 5)),
        "p95": float(np.percentile(finite, 95)),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write an 8-bit RGB PNG with the standard library only."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"PNG input must be uint8 (H, W, 3), got {rgb.shape}")
    height, width = rgb.shape[:2]
    rows = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def render_still(
    xyz: np.ndarray,
    rgb: np.ndarray,
    c2w: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, int]:
    """Project the point cloud into one camera with a depth buffer.

    Returns (image uint8 (H, W, 3), points that landed in view).
    Each point paints a 2x2 block; nearer points win.
    """
    rotation = c2w[:3, :3]
    centre = c2w[:3, 3]
    camera_points = (xyz - centre) @ rotation
    depth = camera_points[:, 2]
    valid = depth > 1e-6
    camera_points, depth, colours = (
        camera_points[valid], depth[valid], rgb[valid],
    )
    u = intrinsics[0, 0] * camera_points[:, 0] / depth + intrinsics[0, 2]
    v = intrinsics[1, 1] * camera_points[:, 1] / depth + intrinsics[1, 2]
    inside = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
    u, v, depth, colours = (
        u[inside].astype(np.int64), v[inside].astype(np.int64),
        depth[inside], colours[inside],
    )
    order = np.argsort(-depth)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for dy in (0, 1):
        for dx in (0, 1):
            image[v[order] + dy, u[order] + dx] = colours[order]
    return image, int(inside.sum())


def convert(
    input_dir: Path,
    output_dir: Path,
    max_points: int | None = DEFAULT_MAX_POINTS,
    reference_cameras: Path | None = None,
    render: bool = True,
) -> dict:
    """Convert one model output directory to a COLMAP scene.

    Returns the front-end record also written to front_end.json.
    max_points=None (the default) writes every point. An explicit
    max_points is a diagnostic-only thinning: it is labelled in
    the record with the total and kept counts, and must never be
    used for a deliverable scene.
    """
    if max_points is not None and max_points <= 0:
        raise ValueError(f"max_points must be positive, got {max_points}")
    data = load_output_dir(Path(input_dir))
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    images_dir = output_dir / "images"
    model_dir = output_dir / "sparse" / "0"
    images_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    frames = len(data["image_names"])
    width, height = (int(data["image_size"][0][0]),
                     int(data["image_size"][0][1]))
    for index, name in enumerate(data["image_names"]):
        write_png(images_dir / Path(name).with_suffix(".png").name,
                  np.asarray(data["images"][index], dtype=np.uint8))

    camera_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {frames}",
    ]
    image_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {frames}, mean observations per image: 0",
    ]
    for index in range(frames):
        intr = data["intrinsics"][index]
        camera_lines.append(
            f"{index + 1} PINHOLE {width} {height} "
            f"{intr[0, 0]:.6f} {intr[1, 1]:.6f} "
            f"{intr[0, 2]:.6f} {intr[1, 2]:.6f}"
        )
        rotation = data["c2w"][index, :3, :3]
        centre = data["c2w"][index, :3, 3]
        quat = rotation_to_quaternion(rotation.T)
        translation = -rotation.T @ centre
        name = Path(data["image_names"][index]).with_suffix(".png").name
        image_lines.append(
            f"{index + 1} {quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} "
            f"{quat[3]:.9f} {translation[0]:.9f} {translation[1]:.9f} "
            f"{translation[2]:.9f} {index + 1} {name}"
        )
        image_lines.append("")
    (model_dir / "cameras.txt").write_text(
        "\n".join(camera_lines) + "\n", encoding="utf-8"
    )
    (model_dir / "images.txt").write_text(
        "\n".join(image_lines) + "\n", encoding="utf-8"
    )

    total_points = len(data["xyz"])
    if max_points is None:
        indices = np.arange(total_points, dtype=np.int64)
    else:
        # Diagnostic thinning only (explicit opt-in, labelled in
        # the record below); never the deliverable default.
        kept = min(total_points, max_points)
        indices = np.linspace(0, total_points - 1, kept).astype(np.int64)
        indices = np.unique(indices)
    point_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]",
        f"# Number of points: {len(indices)}, mean track length: 0",
    ]
    for point_id, index in enumerate(indices, start=1):
        x, y, z = data["xyz"][index]
        r, g, b = (int(value) for value in data["rgb"][index])
        point_lines.append(
            f"{point_id} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0.0"
        )
    (model_dir / "points3D.txt").write_text(
        "\n".join(point_lines) + "\n", encoding="utf-8"
    )

    renders = {}
    if render:
        picks = {
            "first": 0,
            "mid": frames // 2,
            "last": frames - 1,
        }
        for label in RENDER_INDICES:
            index = picks[label]
            image, in_view = render_still(
                data["xyz"], data["rgb"], data["c2w"][index],
                data["intrinsics"][index], width, height,
            )
            render_path = output_dir / "renders" / f"camera-{label}.png"
            write_png(render_path, image)
            renders[label] = {
                "frame_index": int(index),
                "points_in_view": in_view,
                "path": str(render_path.relative_to(output_dir)),
            }

    record = {
        "front_end": {
            "model": data["metadata"].get("model"),
            "mode": data["metadata"].get("mode"),
            "pose_convention": data["metadata"].get("pose_convention"),
            "scale": "monocular, no metric scale",
            "tracks": "none, dense points have no observation tracks",
        },
        "frames": frames,
        "image_size_wh": [width, height],
        "points_total": int(total_points),
        "points_kept": int(len(indices)),
        "points_cap_diagnostic": (
            None if max_points is None else {
                "label": "diagnostic thinning only, not a "
                         "deliverable scene",
                "max_points": int(max_points),
                "points_total": int(total_points),
                "points_kept": int(len(indices)),
                "points_dropped": int(total_points - len(indices)),
            }
        ),
        "intrinsics_median": {
            "fx": float(np.median(data["intrinsics"][:, 0, 0])),
            "fy": float(np.median(data["intrinsics"][:, 1, 1])),
            "cx": float(np.median(data["intrinsics"][:, 0, 2])),
            "cy": float(np.median(data["intrinsics"][:, 1, 2])),
        },
        "cameras": camera_metrics(data["c2w"]),
        "depth": _percentiles(data["depth"]),
        "confidence": _percentiles(data["conf"]),
        "renders": renders,
    }
    if reference_cameras is not None:
        reference = np.load(
            _require(Path(reference_cameras), "reference cameras")
        )
        if "c2w" not in reference.files:
            raise ValueError(
                f"reference cameras file has no c2w array: {reference_cameras}"
            )
        record["reference_alignment"] = align_centres(
            data["c2w"], np.asarray(reference["c2w"], dtype=np.float64)
        )
    (output_dir / "front_end.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert WorldMirror 3 or Delta3R output to a COLMAP scene "
            "for the splat2world pipeline."
        )
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="model output directory")
    parser.add_argument("--output", required=True, type=Path,
                        help="new scene directory to write")
    parser.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS,
                        help="diagnostic only: thin points3D to at most "
                             "this many points (default: no cap, every "
                             "point is written)")
    parser.add_argument("--reference-cameras", type=Path, default=None,
                        help="cameras.npz with c2w poses for residual scoring")
    parser.add_argument("--no-render", action="store_true",
                        help="skip first/mid/last camera stills")
    args = parser.parse_args(argv)
    record = convert(
        args.input, args.output, max_points=args.max_points,
        reference_cameras=args.reference_cameras,
        render=not args.no_render,
    )
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
