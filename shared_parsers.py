"""Shared low-level file-format parsers for splat2world.

One implementation of each file format the pipeline reads in more
than one place, used by both orchestrator.py and validate.py:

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
import os
import struct
from pathlib import Path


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
    with open(path, "rb") as handle:
        # Size from the open handle: a stat taken before the open
        # could describe a different file if the path was replaced
        # in between (audit S4).
        file_size = os.fstat(handle.fileno()).st_size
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
        if 20 + chunk_length > file_size:
            raise ValueError(f"GLB JSON chunk overruns the file: {path}")
        json_bytes = handle.read(chunk_length)
        bin_header = b""
        bin_offset = 20 + chunk_length
        if bin_offset + 8 <= file_size:
            handle.seek(bin_offset)
            bin_header = handle.read(8)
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
        vertex_count = accessors[primitive["attributes"]["POSITION"]]["count"]
        index_count = accessors[primitive["indices"]]["count"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            f"GLB has no readable first mesh primitive with POSITION and "
            f"index accessors: {path}: {error}"
        ) from None
    for _label, _count in (("vertex", vertex_count), ("index", index_count)):
        if isinstance(_count, bool) or not isinstance(_count, int) or _count < 0:
            raise ValueError(
                f"GLB {_label} accessor count is not a non-negative "
                f"integer ({_count!r}): {path}"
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
    for line in images_txt.read_text(
            encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("# Number of images:"):
            rest = stripped[len("# Number of images:"):].strip()
            tokens = rest.split(",", 1)[0].strip().split()
            if not tokens:
                raise ValueError(
                    f"COLMAP images.txt '# Number of images:' header "
                    f"line has no count: {images_txt}"
                )
            return int(tokens[0])
    raise ValueError(
        f"COLMAP images.txt has no '# Number of images:' header line: "
        f"{images_txt}"
    )


def images_txt_entry_count(images_txt: Path) -> int:
    """Registered image count by counting images.txt entries.

    Format: comment lines start with '#'; each image takes two
    lines (the image line, then its points line, which may be
    empty). Raises OSError when the file cannot be read, and
    ValueError when a '# Number of images:' header count is
    present and disagrees with the counted entries.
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
    # Cross-check against the file's own header count when one is
    # present: the two counting rules must agree, and a disagreement
    # means the file does not follow the two-lines-per-image format
    # this counter assumes (audit S3).
    header_count = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# Number of images:"):
            tokens = stripped[len("# Number of images:"):].strip().split(",", 1)[0].strip().split()
            if tokens:
                try:
                    header_count = int(tokens[0])
                except ValueError:
                    header_count = None
            break
    if header_count is not None and header_count != count:
        raise ValueError(
            f"COLMAP images.txt entry count {count} disagrees with "
            f"its header count {header_count}: {images_txt}"
        )
    return count
