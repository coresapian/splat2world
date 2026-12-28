#!/usr/bin/env python3
"""WildTrack3D adapter for splat2world: dynamic-object masks, pruning, isolation.

WildTrack3D tracks objects prompted on the first frame of a video through
every following frame, and reports, per frame and per object: a pixel mask,
a presence score, a metric 3D centre and a metric 3D size, plus a metric
depth map. This adapter turns those outputs into the three things the
splat2world pipeline can act on:

1. ``track`` (run with the WildTrack3D Python, the only subcommand that
   imports the model): detect the prompted object classes on the first of
   the pipeline's extracted frames, track every detected object through
   all frames, and write
     - ``masks_colmap/<image name>.png``: COLMAP feature-extraction masks
       (white = usable pixels, black = tracked dynamic object; COLMAP
       ignores black pixels, so the object never enters the sparse point
       cloud that seeds training),
     - ``masks_sfm/<image name>.png``: the same dynamic region in the
       NeRFICG Colmap dataset's ``sfm_masks`` convention (white = dynamic
       region), for any mask-aware consumer of the undistorted dataset,
     - ``masks_by_object/object_<i>/<image name>.png``: one mask per
       tracked object (white = that object),
     - ``depth/<frame stem>.npy``: the model's metric depth map per frame,
     - ``tracks.json``: per object, per frame score / centre / size /
       mask pixel count, plus the frame-0 prompt boxes.

2. ``warp-masks`` (plain Python + NumPy): the pipeline undistorts its
   images before training, which changes the camera intrinsics. This
   warps every per-object mask from the original frames into the
   undistorted frames, using the two COLMAP models' cameras, so the
   masks line up pixel-for-pixel with the training images and with the
   undistorted poses the pruning step uses. The warp is the standard
   undistortion map: for each undistorted pixel, go to normalised
   coordinates with the undistorted camera, apply the original camera's
   distortion model, project with the original camera, sample nearest.

3. ``prune`` (plain Python + NumPy): after training, remove the
   Gaussians that belong to the tracked dynamic objects from the trained
   splat, and write each tracked object on its own as an isolated splat.
   A Gaussian counts as belonging to object ``i`` in one view when its
   centre projects inside object ``i``'s (warped) mask in that view AND
   its camera-space depth in that view is inside the object's tracked
   depth band for that frame (tracked centre depth plus/minus half the
   object's largest size plus a margin). The depth band is what stops a
   wall behind a walking person, which also projects into the person's
   mask, from being deleted. A Gaussian is pruned when it belongs to any
   object in at least ``--min-fraction`` of the views where it projects
   inside the image (and in at least ``--min-views`` views in total).
   Isolation keeps, per object, the Gaussians that belong to that object
   under the same rule.

No step substitutes another tool or falls back silently: a missing
checkpoint, an undetected prompt class, an unsupported camera model, or
a mask/frame count mismatch stops the run with a named error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# PNG, 8-bit greyscale, standard library only
# ---------------------------------------------------------------------------


def write_png_gray(path: Path, image: np.ndarray) -> None:
    """Write a 2D uint8 array as a greyscale PNG (filter 0 rows)."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"write_png_gray needs a 2D uint8 array, got {image.shape} {image.dtype}")
    height, width = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        out = struct.pack(">I", len(data)) + kind + data
        return out + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def read_png_gray(path: Path) -> np.ndarray:
    """Read a PNG back as a 2D uint8 array.

    Supports the files this module writes, plus ordinary 8-bit greyscale
    and RGB/RGBA PNGs with filter types 0-4 (COLMAP and ffmpeg write
    those). Colour files are reduced to their first channel, which is
    exact for the greyscale masks every producer here writes.
    """
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG file: {path}")
    pos = 8
    width = height = None
    bit_depth = colour_type = None
    idat = bytearray()
    palette = None
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"truncated PNG chunk header: {path}")
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        if pos + 12 + length > len(data):
            raise ValueError(f"truncated PNG chunk body: {path}")
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        if kind == b"IHDR":
            if len(body) != 13:
                raise ValueError(f"malformed PNG IHDR chunk: {path}")
            width, height, bit_depth, colour_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", body
            )
            if interlace != 0:
                raise ValueError(f"interlaced PNG not supported: {path}")
            if bit_depth != 8:
                raise ValueError(f"only 8-bit PNG supported, got bit depth {bit_depth}: {path}")
        elif kind == b"PLTE":
            if len(body) % 3 != 0:
                raise ValueError(f"malformed PNG PLTE chunk: {path}")
            palette = np.frombuffer(body, dtype=np.uint8).reshape(-1, 3)
        elif kind == b"IDAT":
            idat.extend(body)
        elif kind == b"IEND":
            break
        pos += 12 + length
    if width is None or height is None or colour_type not in (0, 2, 3, 4, 6):
        raise ValueError(f"missing or unsupported PNG IHDR in {path}")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour_type]
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    if len(raw) < height * (1 + stride):
        raise ValueError(f"truncated PNG scanlines in {path}")
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    offset = 0
    for row in range(height):
        filt = raw[offset]
        line = np.frombuffer(raw[offset + 1 : offset + 1 + stride], dtype=np.uint8).astype(np.int32)
        offset += 1 + stride
        # RFC 2083: every reconstructed byte is reduced modulo 256
        # before it serves as the left neighbour for the next pixel;
        # accumulating unreduced values corrupts filters 3 and 4.
        if filt == 0:
            recon = line & 0xFF
        elif filt == 1:
            recon = line.copy()
            for i in range(channels, stride):
                recon[i] = (recon[i] + recon[i - channels]) & 0xFF
        elif filt == 2:
            recon = (line + prev.astype(np.int32)) & 0xFF
        elif filt == 3:
            recon = line.copy()
            for i in range(stride):
                left = int(recon[i - channels]) if i >= channels else 0
                recon[i] = (int(recon[i]) + ((left + int(prev[i])) >> 1)) & 0xFF
        elif filt == 4:
            recon = line.copy()
            for i in range(stride):
                a = int(recon[i - channels]) if i >= channels else 0
                b = int(prev[i])
                c = int(prev[i - channels]) if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (int(recon[i]) + pr) & 0xFF
        else:
            raise ValueError(f"unknown PNG filter {filt} in {path}")
        recon_u8 = recon.astype(np.uint8)
        out[row] = recon_u8
        prev = recon_u8
    image = out.reshape(height, width, channels)
    if colour_type == 3:  # palette indices -> first palette channel is exact for grey palettes
        if palette is None:
            raise ValueError(f"palette PNG without a palette: {path}")
        return palette[image[:, :, 0]][:, :, 0]
    return image[:, :, 0]


# ---------------------------------------------------------------------------
# COLMAP binary models
# ---------------------------------------------------------------------------

# model id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def read_cameras_bin(path: Path) -> dict[int, dict]:
    cameras: dict[int, dict] = {}
    with open(path, "rb") as handle:
        (count,) = struct.unpack("<Q", handle.read(8))
        for _ in range(count):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", handle.read(24))
            name, n_params = CAMERA_MODELS[model_id]
            params = np.frombuffer(handle.read(8 * n_params), dtype=np.float64).copy()
            cameras[camera_id] = {
                "model": name,
                "width": int(width),
                "height": int(height),
                "params": params,
            }
    return cameras


def read_images_bin(path: Path) -> list[dict]:
    images: list[dict] = []
    with open(path, "rb") as handle:
        blob = handle.read()
    offset = 0

    def take(fmt: str) -> tuple:
        nonlocal offset
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, blob, offset)
        offset += size
        return values

    (count,) = take("<Q")
    for _ in range(count):
        (image_id,) = take("<i")
        qvec = np.array(take("<4d"), dtype=np.float64)
        tvec = np.array(take("<3d"), dtype=np.float64)
        (camera_id,) = take("<i")
        name_bytes = bytearray()
        while blob[offset] != 0:
            name_bytes.append(blob[offset])
            offset += 1
        offset += 1  # NUL terminator
        (n_points,) = take("<Q")
        offset += n_points * (8 + 8 + 8)  # x, y (float64 each), point3D id (int64)
        images.append(
            {
                "id": image_id,
                "name": name_bytes.decode("utf-8"),
                "camera_id": camera_id,
                "qvec": qvec,
                "tvec": tvec,
            }
        )
    return images


def read_points3d_bin(path: Path) -> list[dict]:
    """Sparse points: position plus (image id, point2D index) observations."""
    points: list[dict] = []
    with open(path, "rb") as handle:
        blob = handle.read()
    offset = 0

    def take(fmt: str) -> tuple:
        nonlocal offset
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, blob, offset)
        offset += size
        return values

    (count,) = take("<Q")
    for _ in range(count):
        (point_id,) = take("<q")
        xyz = np.array(take("<3d"), dtype=np.float64)
        (rgb_r, rgb_g, rgb_b) = take("<3B")
        (error,) = take("<d")
        (track_length,) = take("<Q")
        track = []
        for _ in range(track_length):
            image_id, point2d_idx = take("<ii")
            track.append((image_id, point2d_idx))
        points.append({"id": point_id, "xyz": xyz, "track": track})
    return points


def read_images_bin_with_points(path: Path) -> list[dict]:
    """Images including their 2D point coordinates (needed for depth sampling)."""
    images: list[dict] = []
    with open(path, "rb") as handle:
        blob = handle.read()
    offset = 0

    def take(fmt: str) -> tuple:
        nonlocal offset
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, blob, offset)
        offset += size
        return values

    (count,) = take("<Q")
    for _ in range(count):
        (image_id,) = take("<i")
        qvec = np.array(take("<4d"), dtype=np.float64)
        tvec = np.array(take("<3d"), dtype=np.float64)
        (camera_id,) = take("<i")
        name_bytes = bytearray()
        while blob[offset] != 0:
            name_bytes.append(blob[offset])
            offset += 1
        offset += 1
        (n_points,) = take("<Q")
        xys = np.zeros((n_points, 2), dtype=np.float64)
        point_ids = np.zeros(n_points, dtype=np.int64)
        for i in range(n_points):
            x, y, pid = take("<2dq")
            xys[i] = (x, y)
            point_ids[i] = pid
        images.append(
            {
                "id": image_id,
                "name": name_bytes.decode("utf-8"),
                "camera_id": camera_id,
                "qvec": qvec,
                "tvec": tvec,
                "xys": xys,
                "point3d_ids": point_ids,
            }
        )
    return images


def estimate_depth_scale(
    images_with_points: list[dict],
    cameras: dict[int, dict],
    points: list[dict],
    depth_dir: Path,
) -> dict:
    """Scale between COLMAP units and WildTrack3D metric depth.

    For every sparse point, in every image that observes it: the point's
    camera-space depth in COLMAP units, and the WildTrack3D depth map
    value at the point's pixel (the depth map is in the original frame's
    pixel grid at its own resolution; coordinates are scaled, which is
    approximate under strong distortion but robust in the median over
    thousands of points). The scale is the median ratio, and the spread
    of the ratios is the depth-consistency measure.
    """
    points_by_id = {p["id"]: p for p in points}
    ratios: list[float] = []
    abs_rel: list[float] = []
    colmap_depths: list[float] = []
    model_depths: list[float] = []
    for image in images_with_points:
        depth_path = depth_dir / f"{Path(image['name']).stem}.npy"
        if not depth_path.is_file():
            continue
        depth = np.load(depth_path, allow_pickle=False)
        dh, dw = depth.shape
        camera = cameras[image["camera_id"]]
        width, height = camera["width"], camera["height"]
        rot = qvec_to_rotmat(image["qvec"])
        for (x, y), point_id in zip(image["xys"], image["point3d_ids"]):
            if point_id < 0 or point_id not in points_by_id:
                continue
            xyz = points_by_id[point_id]["xyz"]
            cam = rot @ xyz + image["tvec"]
            if cam[2] <= 0:
                continue
            if not (0.0 <= x < width and 0.0 <= y < height):
                continue
            du = int(round(x * (dw - 1) / max(width - 1, 1)))
            dv = int(round(y * (dh - 1) / max(height - 1, 1)))
            if not (0 <= du < dw and 0 <= dv < dh):
                continue
            model_depth = float(depth[dv, du])
            if model_depth <= 0 or not np.isfinite(model_depth):
                continue
            ratios.append(float(cam[2]) / model_depth)
            abs_rel.append(abs(float(cam[2]) - model_depth) / model_depth)
            colmap_depths.append(float(cam[2]))
            model_depths.append(model_depth)
    if len(ratios) < 50:
        raise RuntimeError(
            f"only {len(ratios)} usable sparse-point depth samples; cannot estimate the COLMAP-to-metric scale"
        )
    ratios_arr = np.array(ratios)
    scale = float(np.median(ratios_arr))
    colmap_arr = np.array(colmap_depths)
    model_arr = np.array(model_depths)
    aligned = model_arr * scale
    rel_after = np.abs(colmap_arr - aligned) / np.maximum(aligned, 1e-9)
    pearson = float(np.corrcoef(colmap_arr, model_arr)[0, 1]) if len(ratios_arr) > 2 else None
    return {
        "scale_colmap_per_metre": scale,
        "n_samples": int(len(ratios_arr)),
        "ratio_p25": float(np.percentile(ratios_arr, 25)),
        "ratio_p75": float(np.percentile(ratios_arr, 75)),
        "median_abs_relative_error_raw": float(np.median(abs_rel)),
        "pearson_correlation": pearson,
        "median_abs_relative_error_after_scale_alignment": float(np.median(rel_after)),
        "fraction_within_25_percent_after_alignment": float((rel_after < 0.25).mean()),
    }


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix (world to camera is R, t as stored)."""
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def camera_intrinsics(camera: dict) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) for the supported camera models."""
    params = camera["params"]
    if camera["model"] == "SIMPLE_PINHOLE" or camera["model"] == "SIMPLE_RADIAL" or camera["model"] == "RADIAL":
        f, cx, cy = params[0], params[1], params[2]
        return f, f, cx, cy
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    return fx, fy, cx, cy


def distort_normalised(camera: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the camera's distortion model to normalised coordinates."""
    model = camera["model"]
    params = camera["params"]
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        return x, y
    if model == "SIMPLE_RADIAL":
        k = params[3]
        r2 = x * x + y * y
        scale = 1.0 + k * r2
        return x * scale, y * scale
    if model == "RADIAL":
        k1, k2 = params[3], params[4]
        r2 = x * x + y * y
        scale = 1.0 + k1 * r2 + k2 * r2 * r2
        return x * scale, y * scale
    if model == "OPENCV":
        k1, k2, p1, p2 = params[4], params[5], params[6], params[7]
        k3 = params[8] if len(params) > 8 else 0.0
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return xd, yd
    raise ValueError(f"unsupported camera model for mask warping: {model}")


def warp_mask(source_mask: np.ndarray, source_camera: dict, target_camera: dict) -> np.ndarray:
    """Warp a boolean mask from the source camera's images into the target camera's.

    The two cameras may have different image sizes: COLMAP's image
    undistorter slightly expands the canvas (a 1920x1080 frame came out
    as 1931x1081). For every target pixel: normalised coordinates from
    the target camera, distortion from the source camera, projection
    with the source camera, nearest-neighbour sample of the source mask.
    """
    if source_mask.shape != (source_camera["height"], source_camera["width"]):
        raise ValueError(
            f"source mask shape {source_mask.shape} does not match the source "
            f"camera's {source_camera['width']}x{source_camera['height']} image"
        )
    sw, sh = source_camera["width"], source_camera["height"]
    width, height = target_camera["width"], target_camera["height"]
    tfx, tfy, tcx, tcy = camera_intrinsics(target_camera)
    sfx, sfy, scx, scy = camera_intrinsics(source_camera)
    rows, cols = np.mgrid[0:height, 0:width]
    x = (cols.astype(np.float64) - tcx) / tfx
    y = (rows.astype(np.float64) - tcy) / tfy
    xd, yd = distort_normalised(source_camera, x, y)
    u = np.round(sfx * xd + scx).astype(np.int64)
    v = np.round(sfy * yd + scy).astype(np.int64)
    valid = (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
    warped = np.zeros((height, width), dtype=bool)
    warped[valid] = source_mask[v[valid], u[valid]]
    return warped


# ---------------------------------------------------------------------------
# Gaussian PLY files (binary little endian, properties from the header)
# ---------------------------------------------------------------------------

_PLY_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "i2",
    "ushort": "u2",
    "int": "i4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
}


def read_gaussian_ply(path: Path) -> tuple[list[tuple[str, str]], np.ndarray]:
    """Return (vertex properties, structured vertex array) of a PLY file."""
    with open(path, "rb") as handle:
        header_lines_raw = []
        saw_end = False
        while True:
            raw_line = handle.readline()
            if not raw_line:
                break
            header_lines_raw.append(raw_line)
            if raw_line.strip() == b"end_header":
                saw_end = True
                break
        if not saw_end:
            raise ValueError(f"PLY header never ends: {path}")
        header = b"".join(header_lines_raw)
        body_start = handle.tell()
    lines = header.decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"only binary little endian PLY is supported: {path}")
    count = None
    properties: list[tuple[str, str]] = []
    in_vertex = False
    for line in lines:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            count = int(parts[2])
            in_vertex = True
        elif parts and parts[0] == "element":
            in_vertex = False
        elif in_vertex and parts and parts[0] == "property":
            if parts[1] == "list":
                raise ValueError(f"list properties are not supported in a Gaussian PLY: {path}")
            properties.append((parts[2], parts[1]))
    if count is None:
        raise ValueError(f"no vertex element in PLY: {path}")
    dtype = np.dtype([(name, "<" + _PLY_DTYPES[kind]) for name, kind in properties])
    vertices = np.fromfile(path, dtype=dtype, count=count, offset=body_start)
    if len(vertices) != count:
        raise ValueError(f"PLY body is short: {path} ({len(vertices)} of {count} vertices)")
    return properties, vertices


def write_gaussian_ply(path: Path, properties: list[tuple[str, str]], vertices: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        + "".join(f"property {kind} {name}\n" for name, kind in properties)
        + "end_header\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)


# ---------------------------------------------------------------------------
# Pruning / isolation by projection into tracked masks
# ---------------------------------------------------------------------------


def project_into_views(
    positions: np.ndarray, images: list[dict], cameras: dict[int, dict]
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per view: (pixel u, pixel v, camera-space z) for every position."""
    projections = []
    for image in images:
        camera = cameras[image["camera_id"]]
        fx, fy, cx, cy = camera_intrinsics(camera)
        rot = qvec_to_rotmat(image["qvec"])
        cam = positions @ rot.T + image["tvec"]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * cam[:, 0] / z + cx
            v = fy * cam[:, 1] / z + cy
        projections.append((u, v, z))
    return projections


def classify_gaussians(
    positions: np.ndarray,
    images: list[dict],
    cameras: dict[int, dict],
    masks_by_object: dict[int, dict[str, np.ndarray]],
    bands: dict[int, dict[str, tuple[float, float] | None]],
    min_views: int,
    min_fraction: float,
) -> dict:
    """Count, per Gaussian, the views where it belongs to each object.

    Returns a dict with boolean arrays: ``dynamic`` (belongs to any
    object under the rule) and ``per_object`` (object index -> boolean
    array), plus the raw count arrays for the report.
    """
    n = len(positions)
    views_in_frame = np.zeros(n, dtype=np.int64)
    views_any = np.zeros(n, dtype=np.int64)
    per_object_counts = {i: np.zeros(n, dtype=np.int64) for i in masks_by_object}
    projections = project_into_views(positions, images, cameras)
    for image, (u, v, z) in zip(images, projections):
        camera = cameras[image["camera_id"]]
        width, height = camera["width"], camera["height"]
        in_frame = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        views_in_frame += in_frame
        if not in_frame.any():
            continue
        ui = np.clip(u.astype(np.int64), 0, width - 1)
        vi = np.clip(v.astype(np.int64), 0, height - 1)
        hit_any = np.zeros(n, dtype=bool)
        for object_index, per_image in masks_by_object.items():
            mask = per_image.get(image["name"])
            if mask is None:
                continue
            band = bands.get(object_index, {}).get(image["name"])
            in_mask = in_frame & mask[vi, ui]
            if band is not None:
                low, high = band
                in_mask &= (z >= low) & (z <= high)
            per_object_counts[object_index] += in_mask
            hit_any |= in_mask
        views_any += hit_any
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction_any = np.where(views_in_frame > 0, views_any / np.maximum(views_in_frame, 1), 0.0)
    dynamic = (views_in_frame >= min_views) & (views_any >= min_views) & (fraction_any >= min_fraction)
    per_object = {}
    for object_index, counts in per_object_counts.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.where(views_in_frame > 0, counts / np.maximum(views_in_frame, 1), 0.0)
        per_object[object_index] = (
            (views_in_frame >= min_views) & (counts >= min_views) & (fraction >= min_fraction)
        )
    return {
        "dynamic": dynamic,
        "per_object": per_object,
        "views_in_frame": views_in_frame,
        "views_any": views_any,
        "fraction_any": fraction_any,
        "per_object_counts": per_object_counts,
    }


# ---------------------------------------------------------------------------
# Subcommand: track (the only one that imports the model)
# ---------------------------------------------------------------------------


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _load_wildtrack_env(src: Path) -> None:
    """Apply the WildTrack3D release model's environment switches.

    The model's architecture is selected by environment variables (the
    UNIFIED_* switches in configs/final/wildtrack3d.env.sh, which the
    upstream launch scripts source before running anything). Building
    the model without them builds a different architecture and the
    checkpoint does not load, so the track subcommand sources that file
    the same way and applies the variables it sets before importing the
    model package.
    """
    import os
    import subprocess

    env_file = src / "configs" / "final" / "wildtrack3d.env.sh"
    if not env_file.is_file():
        raise RuntimeError(f"WildTrack3D environment file not found: {env_file}")
    proc = subprocess.run(
        ["bash", "-c", 'set -a; source "$WT3D_ENV_FILE" >/dev/null 2>&1; env -0'],
        capture_output=True,
        check=True,
        env={**os.environ, "WT3D_ENV_FILE": str(env_file)},
    )
    applied = 0
    for entry in proc.stdout.split(b"\0"):
        if b"=" not in entry:
            continue
        key, value = entry.split(b"=", 1)
        key = key.decode()
        if key.startswith(("UNIFIED_", "WT3D_")) or key == "PYTORCH_CUDA_ALLOC_CONF":
            os.environ[key] = value.decode()
            applied += 1
    if applied == 0:
        raise RuntimeError(f"no UNIFIED_* variables found after sourcing {env_file}")


def _detections_above_floor(
    det: dict, prompts: list[str], min_box_score: float
) -> list[dict]:
    """Every detection at or above the score floor, best score first.

    Each record has the same shape select_prompt_boxes produces:
    box_xyxy, score, prompt, center_m, dims_m. No de-duplication and
    no cap here; the caller decides what to keep.
    """
    order = np.argsort(-np.asarray(det["scores"], dtype=float))
    records: list[dict] = []
    for idx in order:
        if float(det["scores"][idx]) < min_box_score:
            continue
        records.append(
            {
                "box_xyxy": np.asarray(det["boxes2d"][idx], dtype=float).tolist(),
                "score": float(det["scores"][idx]),
                "prompt": prompts[int(det["class_ids"][idx])],
                "center_m": _finite_vec(det["center"][idx], 3),
                "dims_m": _finite_vec(det["dims"][idx], 3),
            }
        )
    return records


def _finite_vec(values, length: int) -> list[float] | None:
    """A vector as plain floats, or None when missing or non-finite.

    tracks.json is strict JSON (written with allow_nan=False): a
    missing centre or size is null, never a NaN token, so any JSON
    reader (including JavaScript in a web viewer) can parse the file.
    """
    if values is None:
        return None
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size != length or not np.isfinite(arr).all():
        return None
    return arr.tolist()


def _rotation_or_none(values) -> list[list[float]] | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=float)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        return None
    return arr.tolist()


def rotation_to_yaw_pitch_roll(rotation) -> list[float] | None:
    """Yaw, pitch, roll in degrees from a 3x3 rotation matrix.

    The same ZYX reading the live GUI uses, so the pipeline file and
    the page always agree: pitch from the first column, yaw and roll
    from the first row and last column.
    """
    R = _rotation_or_none(rotation)
    if R is None:
        return None
    R = np.asarray(R, dtype=float)
    pitch = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return [round(float(yaw), 1), round(float(pitch), 1), round(float(roll), 1)]


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mask_bbox(mask: np.ndarray) -> np.ndarray | None:
    """Bounding box (x0, y0, x1, y1) of the true pixels, or None."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return np.array(
        [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1], dtype=float
    )


def match_detections(
    detections: list[dict],
    active_bboxes: dict[int, np.ndarray | None],
    min_iou: float = 0.3,
) -> tuple[dict[int, int], list[int]]:
    """Match fresh detections to already-tracked objects by box overlap.

    detections are considered best score first (the order
    _detections_above_floor returns). A detection matches the unmatched
    active object whose last known box overlaps it most, when that
    overlap is at least min_iou. Returns (matched, fresh): matched maps
    detection position -> object index; fresh lists the detection
    positions that matched nothing (candidates for new objects).
    """
    matched: dict[int, int] = {}
    used: set[int] = set()
    fresh: list[int] = []
    for det_pos, record in enumerate(detections):
        box = np.asarray(record["box_xyxy"], dtype=float)
        best_obj: int | None = None
        best_iou = min_iou
        for object_index, bbox in active_bboxes.items():
            if object_index in used or bbox is None:
                continue
            overlap = _iou(box, bbox)
            if overlap >= best_iou:
                best_iou = overlap
                best_obj = object_index
        if best_obj is None:
            fresh.append(det_pos)
        else:
            matched[det_pos] = best_obj
            used.add(best_obj)
    return matched, fresh


def union_collapsed(
    union_history: list[int], latest: int, fraction: float
) -> bool:
    """True when the latest union mask area collapsed versus history.

    The comparison point is the median area of the frames before the
    latest one; a collapse means the tracked objects have largely
    left the frame or tracking has lost them, which is the signal to
    re-detect early instead of waiting for the next interval.
    """
    if len(union_history) < 3:
        return False
    reference = float(np.median(np.asarray(union_history[:-1], dtype=float)))
    if reference <= 0:
        return False
    return latest < fraction * reference


def smooth_vectors(
    values: list[list[float] | None], window: int
) -> list[list[float] | None]:
    """Centred moving average over a series of vectors (None = missing).

    The window truncates at the ends. A position stays None when its
    own value is missing; a position with too few valid neighbours
    (under half the window) keeps its raw value. Used for the optional
    centre/size smoothing in tracks.json: raw values are always kept,
    smoothed ones are added beside them.
    """
    if window <= 1:
        return list(values)
    half = window // 2
    out: list[list[float] | None] = []
    for i, value in enumerate(values):
        if value is None:
            out.append(None)
            continue
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        neighbours = [v for v in values[lo:hi] if v is not None]
        if len(neighbours) < max(2, window // 2):
            out.append(list(value))
            continue
        out.append(np.mean(np.asarray(neighbours, dtype=float), axis=0).tolist())
    return out


def select_prompt_boxes(
    det: dict,
    prompts: list[str],
    max_objects: int,
    min_box_score: float = 0.0,
) -> tuple[list[np.ndarray], list[dict]]:
    """Choose which frame-0 detections to track.

    Detections are considered best score first. A detection is dropped
    when its score is under min_box_score, or when its box overlaps an
    already-kept box by more than 0.7 intersection over union (the
    same object found by two prompts). Measured on construction
    footage: the real worker scored 1.25 while every spurious track
    (background shapes prompted as "vehicle" indoors, hard hats
    prompted as "traffic cone") scored 0.54 or less, so a floor around
    0.6 separates them; the default of 0 keeps everything.
    """
    order = np.argsort(-np.asarray(det["scores"], dtype=float))
    boxes: list[np.ndarray] = []
    box_records: list[dict] = []
    for idx in order:
        if float(det["scores"][idx]) < min_box_score:
            continue
        box = np.asarray(det["boxes2d"][idx], dtype=float)
        if any(_iou(box, kept) > 0.7 for kept in boxes):
            continue
        boxes.append(box)
        box_records.append(
            {
                "box_xyxy": box.tolist(),
                "score": float(det["scores"][idx]),
                "prompt": prompts[int(det["class_ids"][idx])],
                "center_m": _finite_vec(det["center"][idx], 3),
                "dims_m": _finite_vec(det["dims"][idx], 3),
            }
        )
        if len(boxes) >= max_objects:
            break
    return boxes, box_records


def cmd_track(args: argparse.Namespace) -> int:
    if args.wildtrack_src is not None:
        _load_wildtrack_env(args.wildtrack_src)
        sys.path.insert(0, str(args.wildtrack_src))
    import time

    from PIL import Image

    if args.wildtrack_src is None:
        # No checkout given: the model package is installed. Find the
        # release environment file beside it and apply it before the
        # model is built (the checkpoint load is what reads the
        # switches; see _load_wildtrack_env).
        import wilddet3d

        package_root = Path(wilddet3d.__file__).resolve().parent.parent
        if (package_root / "configs" / "final" / "wildtrack3d.env.sh").is_file():
            _load_wildtrack_env(package_root)

    from wilddet3d.tracker import WildTrack3D, default_intrinsics, draw_tracks, write_video

    image_paths = sorted(
        p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not image_paths:
        raise RuntimeError(f"no images found in {args.images}")
    frames = []
    for p in image_paths:
        with Image.open(p) as im:
            frames.append(np.asarray(im.convert("RGB")))
    height, width = frames[0].shape[:2]
    for frame, path in zip(frames, image_paths):
        if frame.shape[:2] != (height, width):
            raise RuntimeError(f"frame size mismatch: {path} is {frame.shape}, expected {(height, width)}")
    if args.intrinsics is not None:
        parts = [float(v) for v in args.intrinsics.split(",")]
        if len(parts) != 4:
            raise ValueError(f"--intrinsics takes fx,fy,cx,cy, got {args.intrinsics!r}")
        fx, fy, cx, cy = parts
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        intrinsics_provenance = {"source": "explicit", "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    else:
        K = default_intrinsics(height, width)
        intrinsics_provenance = {
            "source": "default_intrinsics",
            "fx": float(K[0, 0]), "fy": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "note": "focal length guessed by the model library from the frame size; centres and dimensions inherit that guess",
        }
    model = WildTrack3D.from_checkpoint(str(args.checkpoint))
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    n_frames = len(frames)
    redetect_every = int(args.redetect_every)
    # With re-detection on, tracking runs in short segments so fresh
    # detections can be folded in at segment boundaries; with it off
    # the whole clip is one segment, exactly the original behaviour.
    segment_len = 8 if redetect_every > 0 else n_frames

    def run_detection(frame_index: int) -> list[dict]:
        det = model.detect(
            frames[frame_index], K, texts=prompts, score_threshold=args.score_threshold
        )
        return _detections_above_floor(det, prompts, args.min_box_score)

    out = Path(args.out)
    (out / "masks_colmap").mkdir(parents=True, exist_ok=True)
    (out / "masks_sfm").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)

    objects: list[dict] = []
    # object index -> last known 2D box (the box the next segment
    # starts from: a fresh detection box when one matched, otherwise
    # the bounding box of the object's latest mask).
    active_bbox: dict[int, np.ndarray | None] = {}
    detection_events: list[dict] = []

    def add_object(record: dict, start_frame: int) -> int:
        index = len(objects)
        (out / "masks_by_object" / f"object_{index}").mkdir(parents=True, exist_ok=True)
        objects.append(
            {
                "index": index,
                "prompt_box": {
                    "box_xyxy": record["box_xyxy"],
                    "score": record["score"],
                    "prompt": record["prompt"],
                    "center_m": record["center_m"],
                    "dims_m": record["dims_m"],
                },
                "start_frame": start_frame,
                "frames": [],
            }
        )
        active_bbox[index] = np.asarray(record["box_xyxy"], dtype=float)
        return index

    # Frame-0 intake keeps the original selection rules exactly
    # (score floor, 0.7-IoU de-duplication across prompts, cap).
    det0 = model.detect(frames[0], K, texts=prompts, score_threshold=args.score_threshold)
    boxes0, records0 = select_prompt_boxes(det0, prompts, args.max_objects, args.min_box_score)
    for record in records0:
        add_object(record, 0)
    detection_events.append(
        {"frame_index": 0, "detections": len(_detections_above_floor(det0, prompts, args.min_box_score)),
         "new_objects": len(records0)}
    )
    if not objects and redetect_every <= 0:
        raise RuntimeError(
            f"frame-0 detection found no object for prompts {prompts} "
            f"at score threshold {args.score_threshold} and minimum box "
            f"score {args.min_box_score} in {image_paths[0]}"
        )

    started = time.time()
    track_seconds = 0.0
    frames_since_detect = 0
    collapse = False
    union_history: list[int] = []
    results_all: list = []
    pos = 0
    while pos < n_frames:
        if pos > 0 and redetect_every > 0 and (frames_since_detect >= redetect_every or collapse):
            detections = run_detection(pos)
            matched, fresh = match_detections(detections, active_bbox, args.redetect_match_iou)
            for det_pos, object_index in matched.items():
                active_bbox[object_index] = np.asarray(detections[det_pos]["box_xyxy"], dtype=float)
            new_count = 0
            for det_pos in fresh:
                if len(objects) >= args.max_objects:
                    break
                cand_box = np.asarray(detections[det_pos]["box_xyxy"], dtype=float)
                if any(
                    bbox is not None and _iou(cand_box, bbox) > 0.7
                    for bbox in active_bbox.values()
                ):
                    continue
                add_object(detections[det_pos], pos)
                new_count += 1
            detection_events.append(
                {"frame_index": pos, "detections": len(detections), "new_objects": new_count}
            )
            frames_since_detect = 0
            collapse = False
        seg_end = min(n_frames, pos + segment_len)
        seg_objects = [i for i in range(len(objects)) if active_bbox.get(i) is not None]
        if not seg_objects:
            # Nothing tracked yet (frame-0 detection was empty and
            # re-detection has not found anything either): the union
            # masks for these frames are empty, and the loop jumps to
            # the next re-detection point.
            for frame_index in range(pos, seg_end):
                empty = np.zeros((height, width), dtype=bool)
                write_png_gray(out / "masks_colmap" / f"{image_paths[frame_index].name}.png",
                               ((~empty).astype(np.uint8)) * 255)
                write_png_gray(out / "masks_sfm" / f"{image_paths[frame_index].name}.png",
                               (empty.astype(np.uint8)) * 255)
                union_history.append(0)
            frames_since_detect += seg_end - pos
            pos = seg_end
            continue
        boxes_arr = np.stack([active_bbox[i] for i in seg_objects])
        seg_started = time.time()
        results = model.track(frames[pos:seg_end], boxes_arr, K, fps=args.fps)
        track_seconds += time.time() - seg_started
        results_all.extend(results)
        for offset, result in enumerate(results):
            frame_index = pos + offset
            image_path = image_paths[frame_index]
            union = np.zeros((height, width), dtype=bool)
            for local_index, object_index in enumerate(seg_objects):
                mask = result["masks"][local_index] if result["masks"] is not None else np.zeros((height, width), dtype=bool)
                mask = np.asarray(mask, dtype=bool)
                union |= mask
                write_png_gray(
                    out / "masks_by_object" / f"object_{object_index}" / f"{image_path.name}.png",
                    (mask.astype(np.uint8)) * 255,
                )
                center = result["center"][local_index] if result["center"] is not None else None
                dims = result["dims"][local_index] if result["dims"] is not None else None
                rotation = result["R"][local_index] if result.get("R") is not None else None
                score = float(result["score"][local_index])
                mask_bbox = _mask_bbox(mask)
                if mask.sum() > 0:
                    rows_w, cols_w = np.nonzero(mask)
                    mask_centroid = [round(float(cols_w.mean()), 1), round(float(rows_w.mean()), 1)]
                else:
                    mask_centroid = None
                objects[object_index]["frames"].append(
                    {
                        "frame_index": frame_index,
                        "image": image_path.name,
                        "score": score if np.isfinite(score) else None,
                        "center_m": _finite_vec(center, 3),
                        "dims_m": _finite_vec(dims, 3),
                        "rotation": _rotation_or_none(rotation),
                        "yaw_pitch_roll_deg": rotation_to_yaw_pitch_roll(rotation),
                        "mask_bbox_xyxy": mask_bbox.tolist() if mask_bbox is not None else None,
                        "mask_centroid_xy": mask_centroid,
                        "mask_px": int(mask.sum()),
                    }
                )
                if mask_bbox is not None:
                    active_bbox[object_index] = mask_bbox
            # COLMAP convention: white pixels are used, black are ignored.
            write_png_gray(out / "masks_colmap" / f"{image_path.name}.png", ((~union).astype(np.uint8)) * 255)
            # NeRFICG sfm_masks convention (see compute_segmentation_masks):
            # the file holds the segmented region itself, white = region.
            write_png_gray(out / "masks_sfm" / f"{image_path.name}.png", (union.astype(np.uint8)) * 255)
            if result.get("depth") is not None:
                np.save(out / "depth" / f"{image_path.stem}.npy", np.asarray(result["depth"], dtype=np.float32))
            union_history.append(int(union.sum()))
            if redetect_every > 0 and union_collapsed(union_history, union_history[-1], args.redetect_collapse_fraction):
                collapse = True
        frames_since_detect += seg_end - pos
        pos = seg_end
    if args.smooth_window and args.smooth_window > 1:
        for obj in objects:
            smoothed_centres = smooth_vectors([f["center_m"] for f in obj["frames"]], args.smooth_window)
            smoothed_dims = smooth_vectors([f["dims_m"] for f in obj["frames"]], args.smooth_window)
            for record, centre, dims in zip(obj["frames"], smoothed_centres, smoothed_dims):
                record["center_m_smoothed"] = centre
                record["dims_m_smoothed"] = dims
    track_fps = n_frames / track_seconds if track_seconds > 0 else None
    if args.preview:
        late_intake = any(e["new_objects"] > 0 for e in detection_events[1:])
        if len(results_all) == n_frames and objects and not late_intake:
            write_video(
                str(out / "tracked_preview.mp4"),
                draw_tracks(frames, results_all, K, labels=[f"object_{i}" for i in range(len(objects))], show_depth=True),
                fps=max(1, int(round(args.fps))),
            )
        else:
            print("[wildtrack_track] preview skipped: not every frame has a track result", flush=True)
    summary = {
        "schema_version": 2,
        "provenance": {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": _sha256_of_file(Path(args.checkpoint)),
            "checkpoint_bytes": Path(args.checkpoint).stat().st_size,
            "intrinsics": intrinsics_provenance,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rotation_convention": "rotation is the object rotation in camera space; yaw_pitch_roll_deg is the ZYX reading the live GUI uses",
            "dims_order": "width, height, length (metres)",
        },
        "images_dir": str(args.images),
        "n_frames": n_frames,
        "frame_size": [height, width],
        "fps": args.fps,
        "prompts": prompts,
        "n_objects": len(objects),
        "redetect_every": redetect_every,
        "smooth_window": int(args.smooth_window),
        "detection_events": detection_events,
        "track_seconds": track_seconds,
        "track_fps": track_fps,
        "wall_seconds": time.time() - started,
        "objects": objects,
    }
    (out / "tracks.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    gpu_peak_mb = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024))
    except Exception:
        gpu_peak_mb = None
    append_run_log(
        Path(args.log_file) if args.log_file else out / "run_log.jsonl",
        {
            "stage": "track",
            "wall_seconds": round(time.time() - started, 2),
            "track_seconds": round(track_seconds, 2),
            "n_frames": n_frames,
            "n_objects": len(objects),
            "redetect_every": redetect_every,
            "detection_passes": len(detection_events),
            "gpu_peak_mb": gpu_peak_mb,
        },
    )
    print(
        f"[wildtrack_track] {n_frames} frames, {len(objects)} object(s), "
        f"{len(detection_events)} detection pass(es), "
        f"{track_seconds:.1f}s of tracking ({track_fps:.2f} fps)" if track_fps else
        f"[wildtrack_track] {n_frames} frames, {len(objects)} object(s), no tracking ran",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: warp-masks
# ---------------------------------------------------------------------------


def cmd_warp_masks(args: argparse.Namespace) -> int:
    import time

    warp_started = time.time()
    source_cameras = read_cameras_bin(Path(args.model_original) / "cameras.bin")
    target_cameras = read_cameras_bin(Path(args.model_undistorted) / "cameras.bin")
    source_images = {im["name"]: im for im in read_images_bin(Path(args.model_original) / "images.bin")}
    target_images = read_images_bin(Path(args.model_undistorted) / "images.bin")
    masks_in = Path(args.masks_in)
    masks_out = Path(args.masks_out)
    object_dirs = sorted(d for d in masks_in.iterdir() if d.is_dir())
    if not object_dirs:
        raise RuntimeError(f"no per-object mask folders in {masks_in}")
    warped_count = 0
    for image in target_images:
        name = image["name"]
        source_image = source_images.get(name)
        if source_image is None:
            raise RuntimeError(f"image {name} is in the undistorted model but not the original model")
        source_camera = source_cameras[source_image["camera_id"]]
        target_camera = target_cameras[image["camera_id"]]
        for object_dir in object_dirs:
            source_path = object_dir / f"{name}.png"
            if not source_path.is_file():
                # The object was not tracked yet in this frame (it
                # entered the scene later): its warped mask is empty.
                write_png_gray(
                    masks_out / object_dir.name / f"{name}.png",
                    np.zeros((target_camera["height"], target_camera["width"]), dtype=np.uint8),
                )
                warped_count += 1
                continue
            mask = read_png_gray(source_path) > 0
            warped = warp_mask(mask, source_camera, target_camera)
            write_png_gray(masks_out / object_dir.name / f"{name}.png", warped.astype(np.uint8) * 255)
            warped_count += 1
    print(f"[wildtrack_warp] warped {warped_count} masks for {len(target_images)} images", flush=True)
    append_run_log(
        Path(args.log_file) if args.log_file else None,
        {"stage": "warp_masks", "wall_seconds": round(time.time() - warp_started, 2),
         "masks_warped": warped_count, "n_images": len(target_images)},
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: prune
# ---------------------------------------------------------------------------


def depth_band_for_record(
    record: dict, margin: float, use_smoothed: bool = False
) -> tuple[tuple[float, float] | None, str]:
    """Metric depth band (low, high) for one frame record, plus its method.

    With a rotation stored (tracks.json schema 2) the band is the true
    extent of the rotated box along the camera axis: the z range of
    its eight corners, widened by the margin. That is much tighter
    than the original rule for anything not facing the camera — a
    standing person's old band was set by their height (±1.09 m with
    margin) even though their depth extent is their width. Records
    without a rotation fall back to that rule: half the largest
    dimension each way. Returns (None, "none") when the record has no
    usable centre or size.
    """
    center = record.get("center_m")
    dims = record.get("dims_m")
    if use_smoothed:
        center = record.get("center_m_smoothed", center)
        dims = record.get("dims_m_smoothed", dims)
    center = _finite_vec(center, 3)
    dims = _finite_vec(dims, 3)
    if center is None or dims is None:
        return None, "none"
    rotation = _rotation_or_none(record.get("rotation"))
    if rotation is not None:
        R = np.asarray(rotation, dtype=float)
        c = np.asarray(center, dtype=float)
        d = np.abs(np.asarray(dims, dtype=float))
        signs = np.array(
            [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)]
        )
        corners = c + (R @ (signs * d).T).T
        z = corners[:, 2]
        return (float(z.min()) - margin, float(z.max()) + margin), "box_corners"
    half = 0.5 * float(np.max(np.abs(dims))) + margin
    return (float(center[2]) - half, float(center[2]) + half), "max_dim"


def expected_centroid_colmap(
    center_m: list[float], image: dict, scale: float
) -> list[float]:
    """A camera-frame metric centre placed in COLMAP world coordinates.

    COLMAP poses map world to camera as X_cam = R X_world + t, so the
    inverse places the centre: X_world = R^T (scale * X_cam - t).
    """
    rot = qvec_to_rotmat(image["qvec"])
    cam = np.asarray(center_m, dtype=float) * scale
    world = rot.T @ (cam - np.asarray(image["tvec"], dtype=float))
    return world.tolist()


def cmd_prune(args: argparse.Namespace) -> int:
    import time

    prune_started = time.time()
    model_dir = Path(args.model)
    cameras = read_cameras_bin(model_dir / "cameras.bin")
    images = read_images_bin(model_dir / "images.bin")
    images.sort(key=lambda im: im["name"])
    tracks = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
    frames_by_image: dict[str, int] = {}
    # tracks.json objects carry per-frame records in frame order; the
    # pipeline's frame order is the sorted image name order.
    frame_names = [entry["image"] for entry in tracks["objects"][0]["frames"]] if tracks["objects"] else []
    for position, name in enumerate(frame_names):
        frames_by_image[name] = position

    masks_root = Path(args.masks_dir)
    registered_names = {im["name"] for im in images}
    masks_by_object: dict[int, dict[str, np.ndarray]] = {}
    bands: dict[int, dict[str, tuple[float, float] | None]] = {}
    band_methods = {"box_corners": 0, "max_dim": 0, "none": 0}
    skipped_unregistered = 0
    for object_record in tracks["objects"]:
        object_index = int(object_record["index"])
        object_dir = masks_root / f"object_{object_index}"
        per_image: dict[str, np.ndarray] = {}
        band_by_image: dict[str, tuple[float, float] | None] = {}
        for frame_record in object_record["frames"]:
            name = frame_record["image"]
            if name not in registered_names:
                # The tracker wrote a record for every extracted
                # frame, but warp-masks only warps the frames COLMAP
                # registered into the undistorted model. An
                # unregistered frame has no warped mask by design and
                # no view in the classification; skip it instead of
                # failing the whole prune.
                skipped_unregistered += 1
                continue
            mask_path = object_dir / f"{name}.png"
            if not mask_path.is_file():
                raise RuntimeError(f"missing warped mask {mask_path}")
            per_image[name] = read_png_gray(mask_path) > 0
            band, method = depth_band_for_record(
                frame_record, args.band_margin, use_smoothed=args.use_smoothed
            )
            band_by_image[name] = band
            band_methods[method] += 1
        masks_by_object[object_index] = per_image
        bands[object_index] = band_by_image

    properties, vertices = read_gaussian_ply(Path(args.splat))
    positions = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float64)

    # The tracked centres and sizes are metric; COLMAP world units are
    # arbitrary. Estimate the conversion from the sparse points and the
    # WildTrack3D depth maps, then express every depth band in COLMAP
    # units. Without depth maps the scale is taken as 1 (right for a
    # metric pose source) and the report says so.
    depth_scale = {"scale_colmap_per_metre": 1.0, "estimated": False}
    if args.depth_dir is not None:
        images_with_points = read_images_bin_with_points(model_dir / "images.bin")
        points = read_points3d_bin(model_dir / "points3D.bin")
        depth_scale = estimate_depth_scale(images_with_points, cameras, points, Path(args.depth_dir))
        depth_scale["estimated"] = True
    scale = float(depth_scale["scale_colmap_per_metre"])
    for object_index in bands:
        for name, band in list(bands[object_index].items()):
            if band is not None:
                bands[object_index][name] = (band[0] * scale, band[1] * scale)

    result = classify_gaussians(
        positions, images, cameras, masks_by_object, bands, args.min_views, args.min_fraction
    )
    dynamic = result["dynamic"]
    fraction_any = result["fraction_any"]
    eligible = (result["views_in_frame"] >= args.min_views) & (result["views_any"] >= args.min_views)
    borderline = {
        "band": 0.1,
        "just_below_threshold": int(
            (eligible & ~dynamic & (fraction_any >= args.min_fraction - 0.1)).sum()
        ),
        "just_above_threshold": int((dynamic & (fraction_any < args.min_fraction + 0.1)).sum()),
    }
    image_by_name = {im["name"]: im for im in images}
    report = {
        "splat": str(args.splat),
        "gaussians_total": int(len(positions)),
        "gaussians_dynamic": int(dynamic.sum()),
        "gaussians_kept_after_prune": int((~dynamic).sum()),
        "min_views": args.min_views,
        "min_fraction": args.min_fraction,
        "band_margin_m": args.band_margin,
        "depth_scale": depth_scale,
        "band_methods": band_methods,
        "frames_skipped_unregistered": skipped_unregistered,
        "borderline": borderline,
        "views_in_frame_median": float(np.median(result["views_in_frame"])),
        "objects": [],
    }
    write_gaussian_ply(Path(args.pruned_out), properties, vertices[~dynamic])
    isolation_dir = Path(args.isolation_dir)
    for object_record in tracks["objects"]:
        object_index = int(object_record["index"])
        keep = result["per_object"][object_index]
        target = isolation_dir / f"object_{object_index}.ply"
        write_gaussian_ply(target, properties, vertices[keep])
        entry = {
            "index": object_index,
            "prompt": object_record["prompt_box"]["prompt"],
            "gaussians_isolated": int(keep.sum()),
            "file": str(target),
        }
        # Self-check: the isolated cluster's own shape, against what
        # the tracker said the object was. Extents compare directly
        # after the depth scale; the centroid needs the reference
        # frame's pose to land in COLMAP world coordinates.
        kept_positions = positions[keep]
        finite_records = [
            r for r in object_record["frames"]
            if _finite_vec(r.get("center_m"), 3) is not None and _finite_vec(r.get("dims_m"), 3) is not None
        ]
        if len(kept_positions) and finite_records:
            centroid = kept_positions.mean(axis=0)
            extents = kept_positions.max(axis=0) - kept_positions.min(axis=0)
            entry["centroid_colmap"] = centroid.tolist()
            entry["extents_colmap"] = extents.tolist()
            # The expected centroid needs the reference frame's pose;
            # only a frame COLMAP registered has one.
            registered_finite = [
                r for r in finite_records if r["image"] in image_by_name
            ]
            if registered_finite:
                median_record = registered_finite[len(registered_finite) // 2]
                median_dims = np.median(
                    np.asarray([r["dims_m"] for r in registered_finite], dtype=float), axis=0
                )
                expected_centroid = expected_centroid_colmap(
                    median_record["center_m"], image_by_name[median_record["image"]], scale
                )
                entry["expected_centroid_colmap"] = expected_centroid
                entry["centroid_distance_colmap"] = float(
                    np.linalg.norm(centroid - np.asarray(expected_centroid, dtype=float))
                )
                entry["expected_extents_colmap"] = (median_dims * scale).tolist()
        report["objects"].append(entry)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[wildtrack_prune] {report['gaussians_dynamic']} of {report['gaussians_total']} Gaussians "
        f"classified dynamic and removed; pruned splat at {args.pruned_out}",
        flush=True,
    )
    append_run_log(
        Path(args.log_file) if args.log_file else None,
        {
            "stage": "prune",
            "wall_seconds": round(time.time() - prune_started, 2),
            "gaussians_total": report["gaussians_total"],
            "gaussians_dynamic": report["gaussians_dynamic"],
            "depth_scale": report["depth_scale"],
            "band_methods": report["band_methods"],
            "borderline": report["borderline"],
        },
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: depth-check
# ---------------------------------------------------------------------------


def append_run_log(path: Path | None, record: dict) -> None:
    """Append one strict-JSON line to a run log (item 11).

    Every adapter stage writes one record: stage name, wall seconds,
    the counts that describe what it did, and for the track stage the
    peak graphics card memory. The orchestrator points all stages of
    a run at one file in the run's wildtrack folder, so a run's whole
    history is one `run_log.jsonl` that tools can read line by line.
    """
    if path is None:
        return
    entry = {"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, allow_nan=False) + "\n")


def series_stats(values: list[float]) -> dict:
    """Mean, standard deviation, coefficient of variation, min, max."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "cv": None, "min": None, "max": None}
    mean = float(arr.mean())
    std = float(arr.std())
    return {
        "n": int(arr.size),
        "mean": mean,
        "std": std,
        "cv": (std / mean) if mean != 0 else None,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def centre_jitter(records: list[dict]) -> dict:
    """Frame-to-frame centre movement: the track stability measure.

    Only consecutive frame indices with finite centres on both sides
    count. Reports the mean and max step in metres and the total path
    length; a steady object tracked well has a small mean step, a
    jittery or swapping track has a large one.
    """
    steps: list[float] = []
    previous: tuple[int, np.ndarray] | None = None
    for record in records:
        centre = _finite_vec(record.get("center_m"), 3)
        if centre is None:
            previous = None
            continue
        current = (int(record.get("frame_index", -1)), np.asarray(centre, dtype=float))
        if previous is not None and current[0] == previous[0] + 1:
            steps.append(float(np.linalg.norm(current[1] - previous[1])))
        previous = current
    if not steps:
        return {"n_steps": 0, "mean_step_m": None, "max_step_m": None, "path_length_m": 0.0}
    return {
        "n_steps": len(steps),
        "mean_step_m": float(np.mean(steps)),
        "max_step_m": float(np.max(steps)),
        "path_length_m": float(np.sum(steps)),
    }


def cmd_analyse(args: argparse.Namespace) -> int:
    """Item 10: grade a finished track run from its own outputs.

    Reads tracks.json (and the per-object masks when present) and
    reports, per object: presence, score statistics, dimension
    stability, centre jitter, and the mask overlap between
    neighbouring frames. These are the numbers the original proof
    computed with throwaway scripts; now every run can grade itself.
    """
    tracks_path = Path(args.tracks)
    tracks = json.loads(tracks_path.read_text(encoding="utf-8"))
    masks_root = Path(args.masks_dir) if args.masks_dir else tracks_path.parent / "masks_by_object"
    n_frames = int(tracks.get("n_frames", 0))
    objects_out = []
    for obj in tracks.get("objects", []):
        records = obj.get("frames", [])
        start = int(obj.get("start_frame", records[0]["frame_index"] if records else 0))
        span = max(1, n_frames - start)
        present = [r for r in records if (r.get("mask_px") or 0) > 0]
        dims_axes = [[], [], []]
        for r in records:
            dims = _finite_vec(r.get("dims_m"), 3)
            if dims is not None:
                for axis in range(3):
                    dims_axes[axis].append(dims[axis])
        ious: list[float] = []
        object_dir = masks_root / f"object_{obj['index']}"
        previous_mask: np.ndarray | None = None
        previous_index: int | None = None
        for r in records:
            mask_path = object_dir / f"{r['image']}.png"
            if not mask_path.is_file():
                previous_mask = None
                continue
            mask = read_png_gray(mask_path) > 0
            if previous_mask is not None and previous_index is not None and r["frame_index"] == previous_index + 1:
                union = int((mask | previous_mask).sum())
                if union > 0:
                    ious.append(float((mask & previous_mask).sum()) / union)
            previous_mask = mask
            previous_index = r["frame_index"]
        objects_out.append(
            {
                "index": obj["index"],
                "prompt": obj.get("prompt_box", {}).get("prompt"),
                "start_frame": start,
                "frames_recorded": len(records),
                "presence_fraction": len(present) / span,
                "score": series_stats([float(r["score"]) for r in records if r.get("score") is not None]),
                "dims_m": {
                    axis_name: series_stats(dims_axes[axis])
                    for axis, axis_name in enumerate(["width", "height", "length"])
                },
                "centre_jitter": centre_jitter(records),
                "neighbour_mask_iou": series_stats(ious),
            }
        )
    report = {
        "tracks": str(tracks_path),
        "schema_version": tracks.get("schema_version", 1),
        "n_frames": n_frames,
        "n_objects": len(objects_out),
        "objects": objects_out,
    }
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if args.report is not None:
        Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return 0


BOX_EDGES = [
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
]
# Corner order is (sx, sy, sz) with each sign bit in turn:
# index = (sx>0) + 2*(sy>0) + 4*(sz>0). Edges join corners that
# differ in exactly one sign.


def box_corners_world(
    center_m: list[float],
    dims_m: list[float],
    rotation,
    image: dict,
    scale: float,
) -> tuple[list[list[float]], list[list[float]]]:
    """The box's eight corners and its rotation, in COLMAP world units.

    The tracked centre and size are metric, in the reference frame's
    camera space. The reference pose places them in the world:
    X_world = R_img^T (scale * X_cam - t_img), and the object's
    rotation composes the same way, R_world = R_img^T R_obj. A record
    without a rotation is treated as axis-aligned in its camera.
    """
    rot_img = qvec_to_rotmat(image["qvec"])
    centre_world = np.asarray(
        expected_centroid_colmap(center_m, image, scale), dtype=float
    )
    rot_obj = (
        np.asarray(_rotation_or_none(rotation), dtype=float)
        if _rotation_or_none(rotation) is not None
        else np.eye(3)
    )
    rot_world = rot_img.T @ rot_obj
    d = np.abs(np.asarray(dims_m, dtype=float)) * scale
    signs = np.array(
        [[sx, sy, sz] for sz in (-0.5, 0.5) for sy in (-0.5, 0.5) for sx in (-0.5, 0.5)]
    )
    # Reorder to the BOX_EDGES indexing: index = bx + 2*by + 4*bz.
    corners = centre_world + (rot_world @ (signs * d).T).T
    ordered = np.zeros_like(corners)
    for i, (sx, sy, sz) in enumerate(signs):
        j = (1 if sx > 0 else 0) + 2 * (1 if sy > 0 else 0) + 4 * (1 if sz > 0 else 0)
        ordered[j] = corners[i]
    return ordered.tolist(), rot_world.tolist()


def cmd_export_boxes(args: argparse.Namespace) -> int:
    """Item 16: one oriented box per tracked object, in COLMAP world.

    Writes boxes.json (centre, size, rotation, the eight corners and
    the twelve edges per object, all in COLMAP world units) and a
    corners PLY with one coloured point per corner, so a viewer can
    draw the measured boxes over the finished splat. The scale comes
    from the depth maps when a depth folder is given, exactly as the
    prune stage estimates it; without one the scale is 1 and the file
    says so.
    """
    tracks = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
    model_dir = Path(args.model)
    cameras = read_cameras_bin(model_dir / "cameras.bin")
    images = read_images_bin(model_dir / "images.bin")
    image_by_name = {im["name"]: im for im in images}
    depth_scale = {"scale_colmap_per_metre": 1.0, "estimated": False}
    if args.depth_dir is not None:
        images_wp = read_images_bin_with_points(model_dir / "images.bin")
        points = read_points3d_bin(model_dir / "points3D.bin")
        depth_scale = estimate_depth_scale(images_wp, cameras, points, Path(args.depth_dir))
        depth_scale["estimated"] = True
    scale = float(depth_scale["scale_colmap_per_metre"])
    palette = [
        (255, 80, 80), (80, 200, 120), (90, 140, 255), (255, 190, 60),
        (200, 110, 255), (80, 210, 220), (255, 120, 180), (160, 220, 90),
    ]
    objects_out = []
    ply_vertices: list[tuple[float, float, float, int, int, int]] = []
    for obj in tracks.get("objects", []):
        finite = [
            r for r in obj.get("frames", [])
            if _finite_vec(r.get("center_m"), 3) is not None
            and _finite_vec(r.get("dims_m"), 3) is not None
            and r.get("image") in image_by_name
        ]
        if not finite:
            continue
        median_record = finite[len(finite) // 2]
        median_dims = np.median(np.asarray([r["dims_m"] for r in finite], dtype=float), axis=0)
        corners, rot_world = box_corners_world(
            median_record["center_m"],
            median_dims.tolist(),
            median_record.get("rotation"),
            image_by_name[median_record["image"]],
            scale,
        )
        colour = palette[int(obj["index"]) % len(palette)]
        for corner in corners:
            ply_vertices.append((corner[0], corner[1], corner[2], *colour))
        scores = [float(r["score"]) for r in finite if r.get("score") is not None]
        objects_out.append(
            {
                "index": int(obj["index"]),
                "prompt": obj.get("prompt_box", {}).get("prompt"),
                "reference_image": median_record["image"],
                "center_world": np.asarray(corners, dtype=float).mean(axis=0).tolist(),
                "dims_colmap": (median_dims * scale).tolist(),
                "rotation_world": rot_world,
                "corners_world": corners,
                "edges": [list(edge) for edge in BOX_EDGES],
                "n_frames": len(finite),
                "median_score": float(np.median(scores)) if scores else None,
                "colour_rgb": list(colour),
            }
        )
    payload = {
        "schema": "wildtrack-boxes/1",
        "source_tracks": str(args.tracks),
        "units": "COLMAP world units",
        "depth_scale": depth_scale,
        "objects": objects_out,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if args.ply is not None:
        lines = [
            "ply", "format ascii 1.0",
            "comment wildtrack3d box corners; draw edges from boxes.json",
            f"element vertex {len(ply_vertices)}",
            "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue",
            "end_header",
        ]
        for x, y, z, r, g, b in ply_vertices:
            lines.append(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}")
        Path(args.ply).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[wildtrack_export_boxes] {len(objects_out)} box(es) -> {args.out}", flush=True)
    return 0


def cmd_depth_check(args: argparse.Namespace) -> int:
    model_dir = Path(args.model)
    cameras = read_cameras_bin(model_dir / "cameras.bin")
    images = read_images_bin_with_points(model_dir / "images.bin")
    points = read_points3d_bin(model_dir / "points3D.bin")
    import time

    check_started = time.time()
    stats = estimate_depth_scale(images, cameras, points, Path(args.depth_dir))
    stats["estimated"] = True
    append_run_log(
        Path(args.log_file) if getattr(args, "log_file", None) else None,
        {"stage": "depth_check", "wall_seconds": round(time.time() - check_started, 2), **stats},
    )
    print(json.dumps(stats, indent=2), flush=True)
    if args.report is not None:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wildtrack3d_adapter", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    track = sub.add_parser("track", help="detect and track objects over a folder of frames")
    track.add_argument("--images", required=True, type=Path)
    track.add_argument("--out", required=True, type=Path)
    track.add_argument("--checkpoint", required=True, type=Path)
    track.add_argument("--wildtrack-src", type=Path, default=None)
    track.add_argument("--prompts", default="person,construction worker,vehicle")
    track.add_argument("--fps", type=float, default=2.0)
    track.add_argument("--intrinsics", default=None,
                       help="camera intrinsics as fx,fy,cx,cy in pixels; without it the model library's guessed default intrinsics are used and tracks.json says so")
    track.add_argument("--score-threshold", type=float, default=0.3)
    track.add_argument("--min-box-score", type=float, default=0.6,
                       help="drop frame-0 detections under this score before tracking (default 0.6; 0 keeps all; 0.6 separated real objects from spurious ones in construction-footage measurements)")
    track.add_argument("--max-objects", type=int, default=8)
    track.add_argument("--redetect-every", type=int, default=0,
                       help="run detection again every N frames and take in objects that enter the scene late (0 = off, detect on frame 0 only). With it on, tracking runs in segments of 8 frames and boxes are carried forward between detection passes.")
    track.add_argument("--redetect-collapse-fraction", type=float, default=0.35,
                       help="when the tracked mask area of the latest frame falls under this fraction of the running median, re-detect at the next segment boundary instead of waiting for the interval")
    track.add_argument("--redetect-match-iou", type=float, default=0.3,
                       help="a fresh detection belongs to an already-tracked object when its box overlaps that object's last known box by at least this intersection over union")
    track.add_argument("--smooth-window", type=int, default=0,
                       help="also write center_m_smoothed and dims_m_smoothed per frame: a centred moving average over this many frames (0 = off; 3 or 5 is typical). Raw values are always kept.")
    track.add_argument("--preview", action="store_true")
    track.add_argument("--log-file", type=Path, default=None,
                       help="structured run log (JSON lines); default is run_log.jsonl in the output folder")
    track.set_defaults(func=cmd_track)

    warp = sub.add_parser("warp-masks", help="warp per-object masks into the undistorted model")
    warp.add_argument("--model-original", required=True, type=Path)
    warp.add_argument("--model-undistorted", required=True, type=Path)
    warp.add_argument("--masks-in", required=True, type=Path)
    warp.add_argument("--masks-out", required=True, type=Path)
    warp.add_argument("--log-file", type=Path, default=None,
                      help="structured run log (JSON lines) to append this stage's record to")
    warp.set_defaults(func=cmd_warp_masks)

    prune = sub.add_parser("prune", help="remove tracked dynamic Gaussians from a trained splat")
    prune.add_argument("--splat", required=True, type=Path)
    prune.add_argument("--model", required=True, type=Path)
    prune.add_argument("--masks-dir", required=True, type=Path)
    prune.add_argument("--tracks", required=True, type=Path)
    prune.add_argument("--pruned-out", required=True, type=Path)
    prune.add_argument("--isolation-dir", required=True, type=Path)
    prune.add_argument("--report", required=True, type=Path)
    prune.add_argument("--min-views", type=int, default=3)
    prune.add_argument("--min-fraction", type=float, default=0.6)
    prune.add_argument("--band-margin", type=float, default=0.3)
    prune.add_argument("--use-smoothed", action="store_true",
                       help="build depth bands from center_m_smoothed / dims_m_smoothed when tracks.json has them (see track --smooth-window)")
    prune.add_argument("--depth-dir", type=Path, default=None,
                       help="folder of WildTrack3D depth .npy files, used to estimate the COLMAP-to-metric scale for the depth bands")
    prune.add_argument("--log-file", type=Path, default=None,
                       help="structured run log (JSON lines) to append this stage's record to")
    prune.set_defaults(func=cmd_prune)

    depth_check = sub.add_parser("depth-check", help="compare WildTrack3D depth maps against a COLMAP sparse model")
    depth_check.add_argument("--model", required=True, type=Path)
    depth_check.add_argument("--depth-dir", required=True, type=Path)
    depth_check.add_argument("--report", type=Path, default=None)
    depth_check.add_argument("--log-file", type=Path, default=None,
                               help="structured run log (JSON lines) to append this stage's record to")
    depth_check.set_defaults(func=cmd_depth_check)

    analyse = sub.add_parser("analyse", help="grade a finished track run (presence, dimension stability, jitter, mask overlap)")
    analyse.add_argument("--tracks", required=True, type=Path)
    analyse.add_argument("--masks-dir", type=Path, default=None,
                         help="per-object mask folder; default is masks_by_object beside tracks.json")
    analyse.add_argument("--report", type=Path, default=None)
    analyse.set_defaults(func=cmd_analyse)

    export_boxes = sub.add_parser("export-boxes", help="export one oriented box per object in COLMAP world coordinates (boxes.json + corners PLY)")
    export_boxes.add_argument("--tracks", required=True, type=Path)
    export_boxes.add_argument("--model", required=True, type=Path)
    export_boxes.add_argument("--out", required=True, type=Path)
    export_boxes.add_argument("--ply", type=Path, default=None)
    export_boxes.add_argument("--depth-dir", type=Path, default=None,
                              help="folder of WildTrack3D depth .npy files, used to estimate the COLMAP-to-metric scale")
    export_boxes.set_defaults(func=cmd_export_boxes)

    args = parser.parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
