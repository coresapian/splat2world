"""Tests for the ported depth validation gating module.

The gating implementation was ported into this repository from the
run deployment, where it previously lived beside the TSDF stage.
These tests pin its behavior on synthetic arrays: one global scale,
validation flagging of floaters, and gated fill restricted to
low-opacity, in-range, non-sky pixels. They also run a
MapAnything-shaped input (low-resolution candidate depth with a real
confidence map) through the same code, so the port is shown not to
change the behavior MapAnything relied on.

Standard library unittest plus NumPy and OpenCV, following the
pattern of the other test modules in this folder: the tests skip
when NumPy or OpenCV is unavailable.
"""

import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _deps_work():
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_deps_work(), "numpy or cv2 unavailable")
class GateBehaviorTests(unittest.TestCase):
    """Gating behavior on synthetic splat and candidate arrays."""

    def setUp(self):
        import numpy as np

        from depth_validation_gating import GateConfig

        self.np = np
        # Small depth range so the synthetic scene sits inside it.
        self.cfg = GateConfig(d_min=0.5, d_max=50.0, min_floater_blob_px=1)

    def _scene(self, candidate_scale=2.0):
        """Two views: splat depth 10 everywhere, opacity 1.

        The candidate is the same surface at ``candidate_scale`` times
        the splat depth, full resolution, confidence 1, valid
        everywhere. Returns (splat_depths, splat_opacities,
        cand_depths, cand_confs, cand_valids).
        """
        np = self.np
        h, w = 12, 16
        splat_depth = np.full((h, w), 10.0, dtype=np.float32)
        splat_opacity = np.ones((h, w), dtype=np.float32)
        cand_depth = np.full((h, w), 10.0 * candidate_scale, dtype=np.float32)
        cand_conf = np.ones((h, w), dtype=np.float32)
        cand_valid = np.ones((h, w), dtype=bool)
        return (
            [splat_depth.copy(), splat_depth.copy()],
            [splat_opacity.copy(), splat_opacity.copy()],
            [cand_depth.copy(), cand_depth.copy()],
            [cand_conf.copy(), cand_conf.copy()],
            [cand_valid.copy(), cand_valid.copy()],
        )

    def test_one_global_scale_reconciled_across_views(self):
        from depth_validation_gating import validate_and_gate_all_views

        bundles, meta = validate_and_gate_all_views(
            *self._scene(candidate_scale=2.0), cfg=self.cfg
        )
        # Candidate is uniformly twice the splat depth, so the single
        # global scale is 0.5, with no per-view drift.
        self.assertAlmostEqual(meta["global_scale"], 0.5, places=5)
        self.assertAlmostEqual(meta["per_view_ratio_cv"], 0.0, places=5)
        # After scaling, candidate and splat agree: no floaters, and
        # the splat depth (opacity 1 everywhere) is kept untouched.
        self.assertEqual(meta["total_floater_flagged_px"], 0)
        for bundle in bundles:
            self.assertTrue(
                self.np.allclose(bundle.splat_plus_fill_depth, 10.0)
            )

    def test_validation_flags_splat_floaters(self):
        from depth_validation_gating import validate_and_gate_all_views

        np = self.np
        splat_d, splat_o, cand_d, cand_c, cand_v = self._scene()
        # A block of splat pixels far in front of the candidate
        # surface: classic floating artefacts.
        splat_d[0][2:6, 3:7] = 4.0
        bundles, meta = validate_and_gate_all_views(
            splat_d, splat_o, cand_d, cand_c, cand_v, cfg=self.cfg
        )
        self.assertTrue(bundles[0].floater_mask[2:6, 3:7].all())
        self.assertEqual(meta["total_floater_flagged_px"], 16)
        # Flagged floaters are masked out of the splat-only depth.
        self.assertTrue((bundles[0].splat_only_depth[2:6, 3:7] == 0.0).all())
        # The untouched view stays clean.
        self.assertFalse(bundles[1].floater_mask.any())

    def test_gated_fill_only_low_opacity_in_range_non_sky(self):
        from depth_validation_gating import validate_and_gate_all_views

        np = self.np
        h, w = 16, 16
        splat_depth = np.full((h, w), 10.0, dtype=np.float32)
        splat_opacity = np.ones((h, w), dtype=np.float32)
        splat_opacity[:, :8] = 0.2  # left half: splat unconfident
        cand_depth = np.full((h, w), 20.0, dtype=np.float32)  # scale 0.5 -> 10
        cand_depth[12:, :] = 400.0  # scaled to 200: outside d_max
        cand_conf = np.ones((h, w), dtype=np.float32)
        cand_valid = np.ones((h, w), dtype=bool)
        sky = np.zeros((h, w), dtype=bool)
        sky[:, 6:8] = True  # sky strip inside the low-opacity half

        bundles, meta = validate_and_gate_all_views(
            [splat_depth], [splat_opacity], [cand_depth], [cand_conf],
            [cand_valid], sky_masks=[sky], cfg=self.cfg,
        )
        bundle = bundles[0]
        # Fill lands only on rows 0-7, columns 0-5: low opacity, in
        # range, not sky, and inside the edge guard's safe interior
        # (the guard excludes a band above the depth cliff at row 12).
        expected = np.zeros((h, w), dtype=bool)
        expected[0:8, 0:6] = True
        self.assertTrue((bundle.fill_mask == expected).all())
        self.assertTrue((bundle.splat_plus_fill_depth[0:8, 0:6] == 10.0).all())
        # High-opacity rows keep splat depth; out-of-range and sky
        # pixels stay invalid (0.0) rather than filled.
        self.assertTrue((bundle.splat_plus_fill_depth[0:8, 8:] == 10.0).all())
        self.assertTrue((bundle.splat_plus_fill_depth[12:, 0:6] == 0.0).all())
        self.assertTrue((bundle.splat_plus_fill_depth[0:8, 6:8] == 0.0).all())
        self.assertEqual(meta["total_fill_added_px"], int(expected.sum()))

    def test_mapanything_shaped_input_parity(self):
        """Low-resolution candidate with a real confidence map.

        This is the input shape the gating was built for in the
        deployment: candidate depth and confidence at a lower
        resolution than the splat, with an edge the low-resolution
        guard must exclude from upsampling.
        """
        from depth_validation_gating import validate_and_gate_all_views

        np = self.np
        h, w = 24, 32
        splat_depth = np.full((h, w), 8.0, dtype=np.float32)
        # Top half high opacity (the global scale fit needs strict
        # pixels), bottom half unconfident and fill-eligible.
        splat_opacity = np.full((h, w), 0.2, dtype=np.float32)
        splat_opacity[:12, :] = 1.0
        ma_depth = np.full((6, 8), 16.0, dtype=np.float32)  # scale 0.5 -> 8
        ma_depth[:, 6:8] = 3.0  # depth cliff at the right edge
        ma_conf = np.full((6, 8), 0.9, dtype=np.float32)
        ma_valid = np.ones((6, 8), dtype=bool)

        bundles, meta = validate_and_gate_all_views(
            [splat_depth], [splat_opacity], [ma_depth], [ma_conf],
            [ma_valid], cfg=self.cfg,
        )
        self.assertAlmostEqual(meta["global_scale"], 0.5, places=4)
        bundle = bundles[0]
        # The smooth interior is filled at the reconciled depth.
        self.assertTrue((bundle.splat_plus_fill_depth[16:20, 2:6] == 8.0).all())
        # The cliff region is excluded by the edge guard: no fill
        # anywhere near the right-hand columns.
        self.assertFalse(bundle.fill_mask[:, 24:].any())
        self.assertTrue((bundle.splat_plus_fill_depth[12:, 24:] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
