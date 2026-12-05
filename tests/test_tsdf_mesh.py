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


    def test_nan_mean_does_not_poison_raw_extent(self):
        import numpy as np
        import tsdf_mesh
        centres = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        means = np.array([[0.5, 0.0, 0.0]] * 20 + [[np.nan, 0.0, 0.0]])
        robust, raw = tsdf_mesh._robust_extent(centres, means)
        self.assertTrue(np.isfinite(raw))
        self.assertLess(raw, 3.0)
        self.assertTrue(np.isfinite(robust))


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


if __name__ == "__main__":
    unittest.main()
