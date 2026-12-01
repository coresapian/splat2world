"""Unit tests for the TSDF mesh stage script (tsdf_mesh.py).

Standard library ``unittest`` only, in the same style as
test_orchestrator.py. These tests pin the stage's pure helpers: the
pycolmap view-matrix padding and the voxel length derivation
(explicit value, scene mode, subject mode). They never run gsplat,
Open3D, or pycolmap for real.

Run from the repo root with:  python -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

# Make ``tsdf_mesh`` importable both when this file lives in tests/
# (module is in the repo root, the parent directory) and when it sits
# next to the module itself (staging layout).
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import tsdf_mesh  # noqa: E402


def _working_numpy():
    """The numpy module, or None where this environment's is broken.

    Same guard as the instance_recon helper tests in
    test_orchestrator.py: the Mac's numpy is a broken namespace
    package (no array attribute); the helpers need a working numpy.
    The same tests run for real on ai-gpu.
    """
    import numpy

    if getattr(numpy, "array", None) is None:
        return None
    return numpy


class ViewMatrixTests(unittest.TestCase):
    def test_pads_3x4_into_identity_4x4(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        matrix = [
            [1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, 30.0],
        ]
        result = tsdf_mesh._as_view_matrix(matrix)
        self.assertEqual(result.shape, (4, 4))
        self.assertTrue(np.array_equal(result[:3, :4], np.array(matrix)))
        self.assertTrue(
            np.array_equal(result[3], np.array([0.0, 0.0, 0.0, 1.0])))

    def test_passes_4x4_through_unchanged(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        matrix = np.arange(16, dtype=np.float64).reshape(4, 4)
        result = tsdf_mesh._as_view_matrix(matrix)
        self.assertEqual(result.shape, (4, 4))
        self.assertTrue(np.array_equal(result, matrix))

    def test_rejects_other_shapes(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        with self.assertRaises(ValueError):
            tsdf_mesh._as_view_matrix(np.zeros((3, 3)))


class FocalPointTests(unittest.TestCase):
    def test_rays_converge_on_the_point_they_look_at(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        target = np.array([1.0, 2.0, 3.0])
        centres = []
        forwards = []
        for angle in (0.0, 1.7, 3.4, 5.1):
            centre = target + 5.0 * np.array(
                [np.cos(angle), np.sin(angle), 0.4])
            centres.append(centre)
            forwards.append(target - centre)
        result = tsdf_mesh.focal_point(
            np.stack(centres), np.stack(forwards))
        self.assertTrue(np.allclose(result, target, atol=1e-8))


class SubjectExtentTests(unittest.TestCase):
    def _scene(self, np):
        """Orbit capture of a small subject inside a big terrain.

        Cameras ring the origin at radius 5 looking at it. The
        subject is 700 means within about a unit of the origin; the
        terrain is 300 means on a ring 20-80 units out. That is the
        regime a trained splat is in: most of its mass sits on the
        observed subject, and the terrain gets few, far Gaussians.
        Returns (centres, forwards, means, opacities).
        """
        import math
        import random

        rng = random.Random(11)
        centres = []
        forwards = []
        for index in range(8):
            angle = index * 0.7853981633974483
            centre = np.array(
                [5.0 * np.cos(angle), 5.0 * np.sin(angle), 2.0])
            centres.append(centre)
            forwards.append(-centre)
        subject = [
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
             rng.uniform(-0.5, 0.5)]
            for _ in range(700)
        ]
        terrain = []
        for _ in range(300):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            radius = rng.uniform(20.0, 80.0)
            terrain.append(
                [radius * math.cos(angle), radius * math.sin(angle),
                 rng.uniform(-5.0, 5.0)])
        means = np.array(subject + terrain)
        opacities = np.full(len(means), 0.9)
        return np.stack(centres), np.stack(forwards), means, opacities

    def test_subject_box_hugs_the_subject_not_the_terrain(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        centres, forwards, means, opacities = self._scene(np)
        box_min, box_max, _, extent, focal = tsdf_mesh.subject_extent(
            centres, forwards, means, opacities, opacity_threshold=0.5)
        # The whole-scene spread is about 160; the subject box must
        # come from the dense core around the focal point instead.
        self.assertLess(extent, 20.0)
        self.assertTrue(np.allclose(focal, np.zeros(3), atol=0.5))
        self.assertTrue(
            (box_min <= np.array([-0.8, -0.8, -0.4])).all())
        self.assertTrue(
            (box_max >= np.array([0.8, 0.8, 0.4])).all())

    def test_low_opacity_outliers_do_not_widen_the_box(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        centres, forwards, means, opacities = self._scene(np)
        _, _, _, extent, _ = tsdf_mesh.subject_extent(
            centres, forwards, means, opacities, opacity_threshold=0.5)
        # A shell of far, nearly transparent Gaussians is below the
        # fusion threshold and must not move the subject box.
        shell = np.array(
            [[200.0, 0.0, 0.0], [-200.0, 0.0, 0.0],
             [0.0, 200.0, 0.0], [0.0, -200.0, 0.0]] * 25)
        means2 = np.concatenate([means, shell])
        opacities2 = np.concatenate(
            [opacities, np.full(len(shell), 0.1)])
        _, _, _, extent2, _ = tsdf_mesh.subject_extent(
            centres, forwards, means2, opacities2,
            opacity_threshold=0.5)
        self.assertAlmostEqual(extent2, extent, places=9)


class SubjectMarginTests(unittest.TestCase):
    """The subject box margin: pure arithmetic plus the derivation."""

    def test_margin_is_the_stated_fraction_of_the_core_extent(self):
        self.assertEqual(tsdf_mesh.SUBJECT_BOX_MARGIN_FRACTION, 0.125)
        self.assertEqual(tsdf_mesh.subject_margin(8.0), 1.0)
        self.assertEqual(tsdf_mesh.subject_margin(8.0, 0.25), 2.0)
        self.assertEqual(tsdf_mesh.subject_margin(8.0, 0.0), 0.0)

    def test_expand_box_grows_every_side_by_the_margin(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        box_min, box_max = tsdf_mesh.expand_box(
            np.array([0.0, -1.0, 2.0]), np.array([4.0, 1.0, 3.0]), 0.5)
        self.assertTrue(np.allclose(box_min, [-0.5, -1.5, 1.5]))
        self.assertTrue(np.allclose(box_max, [4.5, 1.5, 3.5]))

    def test_margin_round_trips_through_the_expanded_extent(self):
        # Largest side 8.0, fraction 1/8: margin 1.0, expanded 10.0,
        # and the recovery helper returns the same 1.0.
        expanded = 8.0 + 2.0 * tsdf_mesh.subject_margin(8.0)
        self.assertEqual(expanded, 10.0)
        self.assertAlmostEqual(
            tsdf_mesh.margin_from_expanded_extent(expanded), 1.0)

    def test_subject_extent_returns_the_expanded_box(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        centres, forwards, means, opacities = \
            SubjectExtentTests()._scene(np)
        tight_min, tight_max, tight_extent, tight_expanded, _ = \
            tsdf_mesh.subject_extent(
                centres, forwards, means, opacities,
                opacity_threshold=0.5, margin_fraction=0.0)
        # With no margin the core and expanded extents coincide.
        self.assertAlmostEqual(tight_expanded, tight_extent)
        box_min, box_max, core_extent, expanded_extent, _ = \
            tsdf_mesh.subject_extent(
                centres, forwards, means, opacities,
                opacity_threshold=0.5)
        margin = tsdf_mesh.subject_margin(tight_extent)
        self.assertTrue(np.allclose(box_min, tight_min - margin))
        self.assertTrue(np.allclose(box_max, tight_max + margin))
        # Both extents are returned: the core extent is the tight
        # box's largest side, the expanded extent is the returned
        # (expanded) box's largest side.
        self.assertAlmostEqual(core_extent, tight_extent)
        self.assertAlmostEqual(
            expanded_extent, tight_extent + 2.0 * margin)
        # The subject-mode voxel derivation uses the CORE extent
        # (decoupled from the margin), not the expanded box.
        voxel, used = tsdf_mesh.resolve_voxel_length(
            0.0, "subject", 160.0, core_extent)
        self.assertEqual(used, "subject")
        self.assertAlmostEqual(voxel, core_extent / 512.0)
        self.assertNotAlmostEqual(voxel, expanded_extent / 512.0)


class ResolveVoxelLengthTests(unittest.TestCase):
    """Pure arithmetic: these run in every environment."""

    def test_explicit_voxel_length_wins_in_both_modes(self):
        for mode in ("subject", "scene"):
            voxel, used = tsdf_mesh.resolve_voxel_length(
                0.123, mode, 160.0, 9.0)
            self.assertEqual(voxel, 0.123)
            self.assertEqual(used, "explicit")

    def test_scene_mode_derives_from_the_scene_extent(self):
        voxel, used = tsdf_mesh.resolve_voxel_length(
            0.0, "scene", 160.0, 9.0)
        self.assertEqual(voxel, 160.0 / 512.0)
        self.assertEqual(used, "scene")

    def test_subject_mode_derives_from_the_subject_core_extent(self):
        # The fourth argument is the subject CORE extent (unexpanded).
        voxel, used = tsdf_mesh.resolve_voxel_length(
            0.0, "subject", 160.0, 9.0)
        self.assertEqual(voxel, 9.0 / 512.0)
        self.assertEqual(used, "subject")

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            tsdf_mesh.resolve_voxel_length(0.0, "bogus", 160.0, 9.0)


class SubjectVoxelDecouplingTests(unittest.TestCase):
    """The voxel derives from the core extent; the margin only
    widens the fusion box. These pin the RESULTS12 decoupling: with
    the voxel taken from the expanded box, the margin bought coverage
    with resolution (0.0149 -> 0.0187 on the DJI village scene)."""

    def test_voxel_is_the_core_extent_regardless_of_margin(self):
        np = _working_numpy()
        if np is None:
            self.skipTest("numpy is broken in this environment")
        centres, forwards, means, opacities = \
            SubjectExtentTests()._scene(np)
        cores = []
        expanded = []
        for fraction in (0.0, 0.125, 0.25):
            _, _, core, exp, _ = tsdf_mesh.subject_extent(
                centres, forwards, means, opacities,
                opacity_threshold=0.5, margin_fraction=fraction)
            cores.append(core)
            expanded.append(exp)
        # The margin never moves the core extent...
        self.assertAlmostEqual(cores[0], cores[1])
        self.assertAlmostEqual(cores[0], cores[2])
        # ...while the expanded extent grows by two margins a side.
        self.assertAlmostEqual(
            expanded[1],
            cores[0] + 2.0 * tsdf_mesh.subject_margin(cores[0], 0.125))
        self.assertAlmostEqual(
            expanded[2],
            cores[0] + 2.0 * tsdf_mesh.subject_margin(cores[0], 0.25))
        # So the subject-mode voxel is identical at every margin.
        voxels = {
            tsdf_mesh.resolve_voxel_length(0.0, "subject", 160.0, core)
            for core in cores
        }
        self.assertEqual(len(voxels), 1)
        voxel, used = voxels.pop()
        self.assertEqual(used, "subject")
        self.assertAlmostEqual(voxel, cores[0] / 512.0)

    def test_voxel_extent_source_names_the_core_extent(self):
        # The stage record's voxel_extent_source field is this
        # mapping; every mode resolve_voxel_length can return must
        # have a source name.
        self.assertEqual(
            tsdf_mesh.VOXEL_EXTENT_SOURCES["subject"],
            "subject_core_extent")
        self.assertEqual(
            tsdf_mesh.VOXEL_EXTENT_SOURCES["scene"], "scene_extent")
        self.assertEqual(
            tsdf_mesh.VOXEL_EXTENT_SOURCES["explicit"], "explicit")
        for args in ((0.5, "subject", 160.0, 9.0),
                     (0.0, "scene", 160.0, 9.0),
                     (0.0, "subject", 160.0, 9.0)):
            _, used = tsdf_mesh.resolve_voxel_length(*args)
            self.assertIn(used, tsdf_mesh.VOXEL_EXTENT_SOURCES)


if __name__ == "__main__":
    unittest.main()
