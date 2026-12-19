"""Shared low-level file-format parsers for splat2world.

One implementation of each file format the pipeline reads in more
than one place, used by both orchestrator.py and validate.py:

- PLY file headers (ascii and binary), reading line-by-line up to the
  exact 'end_header' line so comments mentioning 'end_header' never
  truncate header parsing and binary bodies are never decoded,
- the GLB container header and JSON chunk (the binary chunk is
  never decoded; only its 8-byte header is returned for callers
  that validate it),
- COLMAP's registered-image counts, from images.bin (the mapper's
  default binary model) and from images.txt (two counting rules:
  the file's own "# Number of images:" header line, and counting
  the image entries themselves - both are kept because the two
  callers were written against different contracts, raising versus
  returning None; the format logic underneath is now shared).

Standard library only. Before the 2026-11-30 review remediation
each caller carried its own copy of this logic, and the copies had
already diverged: validate.py could not read images.bin at all,
and both GLB readers loaded whole multi-gigabyte files into memory
to read a header. Divergence like that is what this module exists
to prevent.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

_MAX_GLB_JSON_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap for JSON chunk


def ply_header_info(path: Path, max_bytes: int = 65536) -> dict:
    """Parse a PLY file header without decoding the body.

    Returns {"format": str, "vertex": int, "face": int}, where a
    missing face element counts as 0. Stops at the exact 'end_header'
    line so comments containing 'end_header' cannot cut off parsing
    and binary body bytes are never decoded. Raises ValueError naming
    the defect and OSError when the file cannot be read.
    """
    path = Path(path)
    lines: list[str] = []
    bytes_read = 0
    saw_end_header = False
    with open(path, "rb") as handle:
        while bytes_read < max_bytes:
            raw_line = handle.readline(max_bytes - bytes_read)
            if not raw_line:
                break
            bytes_read += len(raw_line)
            try:
                line = raw_line.decode("ascii").strip()
            except UnicodeDecodeError:
                raise ValueError(f"PLY header is not ASCII text: {path}") from None
            lines.append(line)
            if line == "end_header":
                saw_end_header = True
                break
    if not lines or lines[0] != "ply":
        raise ValueError(f"not a PLY file (missing 'ply' magic line): {path}")
    if not saw_end_header:
        raise ValueError(
            f"PLY file has no end_header line within {max_bytes} bytes: {path}"
        )
    ply_format = None
    counts: dict[str, int] = {}
    for line in lines[1:-1]:
        if line.startswith("format "):
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"malformed PLY format line {line!r} in {path}")
            ply_format = parts[1]
        elif line.startswith("element "):
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"malformed PLY element line {line!r} in {path}")
            try:
                count = int(parts[2])
            except ValueError:
                raise ValueError(
                    f"malformed PLY element count {line!r} in {path}"
                ) from None
            if count < 0:
                raise ValueError(
                    f"negative PLY element count {line!r} in {path}"
                )
            counts[parts[1]] = count
    if ply_format is None:
        raise ValueError(f"PLY file has no format line: {path}")
    if "vertex" not in counts:
        raise ValueError(f"PLY file has no vertex element: {path}")
    return {
        "format": ply_format,
        "vertex": counts["vertex"],
        "face": counts.get("face", 0),
    }


def parse_ply_header_lenient(path: Path) -> dict | None:
    """Return {'format': str, 'vertex': int, 'face': int}, or None."""
    try:
        return ply_header_info(path)
    except (OSError, ValueError):
        return None


def glb_header_json(path: Path):
    """Read a GLB's header and JSON chunk.

    Returns (file_size, declared_length, document, bin_header):
    the file's size in bytes, the total length the GLB header
    declares, the parsed JSON document, and the binary chunk's
    8-byte header (empty when the file ends before it). Only the
    12-byte GLB header, the JSON chunk header, the JSON bytes, and
    the binary chunk header are read - never the binary payload.

    Raises ValueError naming the defect when the container is not
    a version 2 GLB with a JSON first chunk whose declared length
    matches the file size, and OSError when the file cannot be
    read at all.
    """
    path = Path(path)
    file_size = path.stat().st_size
    with open(path, "rb") as handle:
        header = handle.read(20)
        if len(header) < 20:
            raise ValueError(f"GLB file is truncated (under 20 bytes): {path}")
        magic, version, declared = struct.unpack_from("<4sII", header, 0)
        if magic != b"glTF":
            raise ValueError(f"GLB file has bad magic bytes (not glTF): {path}")
        if version != 2:
            raise ValueError(
                f"GLB file is not version 2 (found {version}): {path}")
        if declared != file_size:
            raise ValueError(
                f"GLB declared length {declared} does not match file "
                f"size {file_size}: {path}")
        chunk_length, chunk_type = struct.unpack_from("<I4s", header, 12)
        if chunk_type != b"JSON":
            raise ValueError(f"GLB first chunk is not JSON: {path}")
        if chunk_length > _MAX_GLB_JSON_BYTES:
            raise ValueError(
                f"GLB JSON chunk length {chunk_length} exceeds limit: {path}")
        if 20 + chunk_length > file_size:
            raise ValueError(f"GLB JSON chunk overruns the file: {path}")
        json_bytes = handle.read(chunk_length)
        bin_header = b""
        bin_offset = 20 + chunk_length
        if bin_offset + 8 <= file_size:
            handle.seek(bin_offset)
            bin_header = handle.read(8)
            bin_length, bin_type = struct.unpack("<I4s", bin_header)
            if bin_type == b"BIN\x00" and bin_offset + 8 + bin_length > file_size:
                raise ValueError(
                    f"GLB BIN chunk overruns the file: {path}")
    try:
        document = json.loads(json_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"GLB JSON chunk does not parse: {path}: {error}") from None
    return file_size, declared, document, bin_header


def glb_first_primitive_counts(document, path: Path) -> tuple[int, int]:
    """(vertex_count, triangle_count) of a GLB document's first mesh.

    The first mesh's first primitive carries the geometry: its
    POSITION accessor's count is the vertex count, and its index
    accessor's count divided by 3 is the triangle count. Raises
    ValueError naming the defect when the structure is not that.
    """
    try:
        primitive = document["meshes"][0]["primitives"][0]
        accessors = document["accessors"]
        pos_idx = primitive["attributes"]["POSITION"]
        idx_idx = primitive["indices"]
        if (
            isinstance(pos_idx, bool) or not isinstance(pos_idx, int) or pos_idx < 0
            or isinstance(idx_idx, bool) or not isinstance(idx_idx, int) or idx_idx < 0
        ):
            raise ValueError(
                f"GLB accessor indices must be non-negative integers: {path}"
            )
        vertex_count = accessors[pos_idx]["count"]
        index_count = accessors[idx_idx]["count"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            f"GLB has no readable first mesh primitive with POSITION and "
            f"index accessors: {path}: {error}"
        ) from None
    if (
        isinstance(vertex_count, bool)
        or not isinstance(vertex_count, int)
        or vertex_count < 0
    ):
        raise ValueError(
            f"GLB POSITION accessor count is invalid ({vertex_count!r}): {path}"
        )
    if (
        isinstance(index_count, bool)
        or not isinstance(index_count, int)
        or index_count < 0
    ):
        raise ValueError(
            f"GLB index accessor count is invalid ({index_count!r}): {path}"
        )
    if primitive.get("mode", 4) != 4:
        raise ValueError(
            f"GLB first primitive is not triangles (mode "
            f"{primitive.get('mode')}): {path}"
        )
    if index_count % 3 != 0:
        raise ValueError(
            f"GLB index count {index_count} is not divisible by 3: {path}"
        )
    return int(vertex_count), int(index_count) // 3


def images_bin_count(images_bin: Path) -> int:
    """Registered image count from a COLMAP binary model.

    images.bin opens with the count as a little-endian unsigned
    64-bit integer. Raises ValueError when the file is truncated
    (under 8 bytes) and OSError when it cannot be read.
    """
    with open(images_bin, "rb") as handle:
        head = handle.read(8)
    if len(head) != 8:
        raise ValueError(
            f"COLMAP images.bin is truncated (under 8 bytes): {images_bin}")
    return struct.unpack("<Q", head)[0]


def images_txt_header_count(images_txt: Path) -> int:
    """Registered image count from images.txt's own header line.

    COLMAP writes "# Number of images: N, ..." in the comment
    header. Raises ValueError when no such line exists and OSError
    when the file cannot be read.
    """
    with open(images_txt, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("# Number of images:"):
                rest = stripped[len("# Number of images:"):].strip()
                tokens = rest.split(",", 1)[0].strip().split()
                if not tokens:
                    raise ValueError(
                        f"COLMAP images.txt has an empty '# Number of images:' "
                        f"header line: {images_txt}"
                    )
                return int(tokens[0])
            if stripped and not stripped.startswith("#"):
                break
    raise ValueError(
        f"COLMAP images.txt has no '# Number of images:' header line: "
        f"{images_txt}"
    )


def images_txt_entry_count(images_txt: Path) -> int:
    """Registered image count by counting images.txt entries.

    Format: comment lines start with '#'; each image takes two
    lines (the image line, then its points line, which may be
    empty). Raises OSError when the file cannot be read.
    """
    lines = images_txt.read_text(
        encoding="utf-8", errors="replace").splitlines()
    count = 0
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        count += 1
        index += 1  # skip the points line for this image
    return count
