"""Unit tests for shared_parsers.py (added by the 2026-12-04 audit).

The shared parsers had no direct tests: every caller tested through
its own fixtures, so a parser-level contract break (an IndexError
where ValueError was promised, a header/entry count disagreement
silently accepted) had no failing test. These pin the contracts the
module docstrings state.
"""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import shared_parsers  # noqa: E402


class ImagesTxtHeaderCountTests(unittest.TestCase):
    def test_reads_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            path.write_text("# Number of images: 42, mean observations per image: 3\n")
            self.assertEqual(shared_parsers.images_txt_header_count(path), 42)

    def test_empty_header_value_raises_value_error_not_index_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            path.write_text("# Number of images:\n")
            with self.assertRaises(ValueError):
                shared_parsers.images_txt_header_count(path)

    def test_missing_header_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            path.write_text("# some other comment\n")
            with self.assertRaises(ValueError):
                shared_parsers.images_txt_header_count(path)


class ImagesTxtEntryCountTests(unittest.TestCase):
    def test_counts_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            path.write_text("1 1 0 0 0 0 0 0 1 a.jpg\n\n2 1 0 0 0 0 0 0 1 b.jpg\n0.1 0.2\n")
            self.assertEqual(shared_parsers.images_txt_entry_count(path), 2)

    def test_header_disagreement_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            path.write_text(
                "# Number of images: 3\n"
                "1 1 0 0 0 0 0 0 1 a.jpg\n\n")
            with self.assertRaises(ValueError):
                shared_parsers.images_txt_entry_count(path)


class GlbCountsTests(unittest.TestCase):
    def test_negative_accessor_count_rejected(self):
        document = {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "accessors": [{"count": -3}, {"count": 3}],
        }
        with self.assertRaises(ValueError):
            shared_parsers.glb_first_primitive_counts(document, Path("x.glb"))

    def test_float_accessor_count_rejected(self):
        document = {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "accessors": [{"count": 12.9}, {"count": 3}],
        }
        with self.assertRaises(ValueError):
            shared_parsers.glb_first_primitive_counts(document, Path("x.glb"))

    def test_valid_counts(self):
        document = {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "accessors": [{"count": 12}, {"count": 30}],
        }
        self.assertEqual(
            shared_parsers.glb_first_primitive_counts(document, Path("x.glb")),
            (12, 10),
        )


class ImagesBinCountTests(unittest.TestCase):
    def test_truncated_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.bin"
            path.write_bytes(b"\x01\x02")
            with self.assertRaises(ValueError):
                shared_parsers.images_bin_count(path)

    def test_reads_u64(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.bin"
            path.write_bytes(struct.pack("<Q", 7) + b"\x00" * 16)
            self.assertEqual(shared_parsers.images_bin_count(path), 7)


if __name__ == "__main__":
    unittest.main()
