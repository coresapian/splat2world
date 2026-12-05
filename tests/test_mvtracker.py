"""Unit tests for the MVTracker capture and adapter modules.

Added by the 2026-12-04 audit: these two modules shipped with no
tests in the repo at all (their only verification lived outside the
repo), and the negative-offset wrap-around the audit found in
mvtracker_capture.simultaneous is exactly the kind of defect one
unit test would have caught. Fixtures are small synthetic frame
folders written with OpenCV; they prove the alignment and packaging
logic, and are not capture evidence.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _deps_work():
    try:
        import cv2  # noqa: F401
        import numpy as np
        return hasattr(np, "asarray")
    except Exception:
        return False


@unittest.skipUnless(_deps_work(), "working numpy/cv2 not available")
class CaptureTests(unittest.TestCase):
    def _feed(self, root: Path, name: str, count: int, value: int = 40):
        import cv2
        import numpy as np
        feed = root / name
        feed.mkdir(parents=True)
        for i in range(count):
            img = np.full((8, 8), value, dtype=np.uint8)
            cv2.imwrite(str(feed / f"{i:06d}.jpg"), img)
        return feed

    def test_list_frames_ignores_directories(self):
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            feed = self._feed(Path(tmp), "cam", 3)
            (feed / "fake.jpg").mkdir()
            self.assertEqual(len(cap.list_frames(feed)), 3)

    def test_negative_offset_is_rejected_not_wrapped(self):
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            a = self._feed(Path(tmp), "a", 5)
            b = self._feed(Path(tmp), "b", 5)
            with self.assertRaises(ValueError):
                cap.simultaneous([a, b], Path(tmp) / "out",
                                 offsets=[0, -2], use_flash=False)

    def test_offset_beyond_feed_is_rejected(self):
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            a = self._feed(Path(tmp), "a", 5)
            b = self._feed(Path(tmp), "b", 5)
            with self.assertRaises(ValueError):
                cap.simultaneous([a, b], Path(tmp) / "out",
                                 offsets=[0, 5], use_flash=False)

    def test_explicit_offsets_align_and_report_honestly(self):
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            a = self._feed(Path(tmp), "a", 6)
            b = self._feed(Path(tmp), "b", 6)
            out = Path(tmp) / "out"
            report = cap.simultaneous([a, b], out, offsets=[0, 2],
                                      use_flash=False)
            self.assertEqual(report["sync_source"], "explicit offsets")
            self.assertEqual(report["frames_out"], 4)
            rows = (out / "manifest.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 1 + 4 * 2)

    def test_no_flash_run_reports_assumed_zero_offsets(self):
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            a = self._feed(Path(tmp), "a", 4)
            b = self._feed(Path(tmp), "b", 4)
            report = cap.simultaneous([a, b], Path(tmp) / "out",
                                      offsets=None, use_flash=False)
            self.assertEqual(report["sync_source"],
                             "assumed zero offsets (no flash detection)")

    def test_flash_detection_needs_a_real_jump(self):
        import numpy as np
        import mvtracker_capture as cap
        ramp = np.linspace(40.0, 60.0, 30, dtype=np.float32)
        with self.assertRaises(ValueError):
            cap.detect_flash_frame(ramp)
        flash = np.array([40.0] * 10 + [200.0] + [40.0] * 10,
                         dtype=np.float32)
        idx, jump = cap.detect_flash_frame(flash)
        self.assertEqual(idx, 10)
        self.assertGreater(jump, 100.0)

    def test_repeat_passes_rejects_bad_frames_out_and_trims(self):
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            a = self._feed(Path(tmp), "a", 5)
            b = self._feed(Path(tmp), "b", 5)
            with self.assertRaises(ValueError):
                cap.repeat_passes([a, b], Path(tmp) / "o1", frames_out=-3)
            with self.assertRaises(ValueError):
                cap.repeat_passes([a, b], Path(tmp) / "o2",
                                  trims=[(0, 5)])
            report = cap.repeat_passes([a, b], Path(tmp) / "o3")
            self.assertEqual(report["frames_out"], 5)

    def test_manifest_round_trip_with_comma_in_path(self):
        import mvtracker_adapter as ad
        import mvtracker_capture as cap
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            rows = [(0, 0, "frames, with comma/000001.jpg")]
            cap._write_outputs(out, rows, {"method": "test"})
            loaded = ad.read_manifest(out / "manifest.csv")
            self.assertEqual(loaded[0]["image"], "frames, with comma/000001.jpg")
            report = json.loads((out / "alignment_report.json").read_text())
            self.assertEqual(report["method"], "test")


@unittest.skipUnless(_deps_work(), "working numpy/cv2 not available")
class AdapterTests(unittest.TestCase):
    def _scene(self, root: Path):
        import cv2
        import numpy as np
        images = root / "images"
        depths = root / "depths"
        images.mkdir(parents=True)
        depths.mkdir(parents=True)
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        cv2.imwrite(str(images / "a.jpg"), img)
        np.save(depths / "a.npy", np.ones((8, 8), dtype=np.float32))
        cam = {"name": "a.jpg", "K": np.eye(3, dtype=np.float32),
               "extr": np.zeros((3, 4), dtype=np.float32),
               "width": 8, "height": 8}
        return images, depths, {"a.jpg": cam}

    def test_assemble_happy_path(self):
        import numpy as np
        import mvtracker_adapter as ad
        with tempfile.TemporaryDirectory() as tmp:
            images, depths, cams = self._scene(Path(tmp))
            rows = [{"frame": 0, "view": 0, "image": "a.jpg", "depth": "a.npy"}]
            rgbs, d, intrs, extrs = ad.assemble(rows, images, depths, cams)
            self.assertEqual(rgbs.shape, (1, 1, 3, 8, 8))
            self.assertTrue((d == 1.0).all())

    def test_missing_depth_file_is_value_error_not_attribute_error(self):
        import mvtracker_adapter as ad
        with tempfile.TemporaryDirectory() as tmp:
            images, depths, cams = self._scene(Path(tmp))
            (depths / "bad.png").write_bytes(b"not an image")
            rows = [{"frame": 0, "view": 0, "image": "a.jpg", "depth": "bad.png"}]
            with self.assertRaises(ValueError):
                ad.assemble(rows, images, depths, cams)

    def test_unknown_camera_is_value_error_not_key_error(self):
        import mvtracker_adapter as ad
        with tempfile.TemporaryDirectory() as tmp:
            images, depths, cams = self._scene(Path(tmp))
            rows = [{"frame": 0, "view": 0, "image": "zzz.jpg", "depth": "a.npy"}]
            with self.assertRaises(ValueError):
                ad.assemble(rows, images, depths, cams)

    def test_read_manifest_errors_name_the_row(self):
        import mvtracker_adapter as ad
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.csv"
            path.write_text("frame,view,image,depth\nX,0,a.jpg,a.npy\n")
            with self.assertRaises(ValueError) as ctx:
                ad.read_manifest(path)
            self.assertIn("row 2", str(ctx.exception))
            path.write_text("frame,view,image,depth\n")
            with self.assertRaises(ValueError):
                ad.read_manifest(path)

    def test_validate_bundle_rejects_non_finite_depth(self):
        import numpy as np
        import mvtracker_adapter as ad
        rgbs = np.zeros((1, 2, 3, 4, 4), dtype=np.uint8)
        depths = np.ones((1, 2, 1, 4, 4), dtype=np.float32)
        depths[0, 0, 0, 0, 0] = np.nan
        intrs = np.tile(np.eye(3, dtype=np.float32), (1, 2, 1, 1))
        extrs = np.zeros((1, 2, 3, 4), dtype=np.float32)
        qp = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            ad.validate_bundle(rgbs, depths, intrs, extrs, qp)

    def test_normalization_scale_rejects_non_positive_target(self):
        import numpy as np
        import mvtracker_adapter as ad
        extrs = np.zeros((1, 1, 3, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            ad.normalization_scale(extrs, target_radius=0.0)


if __name__ == "__main__":
    unittest.main()
