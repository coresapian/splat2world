"""Unit tests for tsdf_mesh helpers (review Priority 1 / section 7).

Standard library unittest only. The helpers under test need a
working numpy; on a machine where numpy is missing or shadowed by a
broken namespace package these tests skip, like the orchestrator
fast-path tests.
"""

import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _numpy_works():
    try:
        import numpy as np
        return hasattr(np, "asarray") and hasattr(np, "percentile")
    except Exception:
        return False


@unittest.skipUnless(_numpy_works(), "working numpy not available")
class RobustExtentTests(unittest.TestCase):
    def test_floater_does_not_inflate_robust_extent(self):
        import numpy as np
        import tsdf_mesh
        centres = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        rng = np.random.default_rng(7)
        means = rng.uniform(0.0, 2.0, size=(2000, 3))
        means[0] = (200.0, 0.0, 0.0)  # one floater at 100x the scene
        opacities = np.full(2000, 0.9)
        robust, raw = tsdf_mesh._robust_extent(centres, means, opacities)
        self.assertGreater(raw, 190.0)
        self.assertLess(robust, 3.0)
        self.assertGreater(robust, 1.5)

    def test_low_opacity_means_are_ignored(self):
        import numpy as np
        import tsdf_mesh
        centres = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        means = np.array([[0.5, 0.0, 0.0]] * 50 + [[500.0, 0.0, 0.0]] * 50)
        opacities = np.array([0.9] * 50 + [0.1] * 50)
        robust, raw = tsdf_mesh._robust_extent(centres, means, opacities)
        self.assertGreater(raw, 400.0)
        self.assertLess(robust, 2.0)


@unittest.skipUnless(_numpy_works(), "working numpy not available")
class CamFromWorldTests(unittest.TestCase):
    def test_property_and_method_shapes_both_work(self):
        import numpy as np
        import tsdf_mesh

        class Rigid:
            def __init__(self, m):
                self._m = m
            def matrix(self):
                return self._m

        class RigidProp:
            def __init__(self, m):
                self.matrix = m

        class ImageMethod:
            def __init__(self, rigid):
                self._rigid = rigid
            def cam_from_world(self):
                return self._rigid

        class ImageProp:
            def __init__(self, rigid):
                self.cam_from_world = rigid

        m = np.eye(4)
        for image in (ImageMethod(Rigid(m)), ImageProp(Rigid(m)),
                      ImageMethod(RigidProp(m)), ImageProp(RigidProp(m))):
            result = tsdf_mesh._cam_from_world_matrix(image)
            self.assertTrue(np.array_equal(np.asarray(result), m))

    def test_3x4_matrix_is_padded_to_4x4(self):
        import numpy as np
        import tsdf_mesh

        class Rigid:
            def __init__(self, m):
                self.matrix = m

        class Image:
            def __init__(self, rigid):
                self.cam_from_world = rigid

        m34 = np.arange(12, dtype=np.float64).reshape(3, 4)
        result = tsdf_mesh._cam_from_world_matrix(Image(Rigid(m34)))
        self.assertEqual(result.shape, (4, 4))
        self.assertTrue(np.array_equal(result[:3, :4], m34))
        self.assertTrue(
            np.array_equal(result[3], np.array([0.0, 0.0, 0.0, 1.0]))
        )

    def test_bad_shape_raises(self):
        import numpy as np
        import tsdf_mesh

        class Rigid:
            def __init__(self, m):
                self.matrix = m

        class Image:
            def __init__(self, rigid):
                self.cam_from_world = rigid

        with self.assertRaises(ValueError):
            tsdf_mesh._cam_from_world_matrix(
                Image(Rigid(np.eye(3, dtype=np.float64)))
            )


if __name__ == "__main__":
    unittest.main()
