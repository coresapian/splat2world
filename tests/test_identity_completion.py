"""Unit tests for identity_completion (GAIN-GS completion stage port).

Standard library unittest, in the style of the other test modules in
this repository. The loader tests need numpy and plyfile; the fill
tests also need torch. On a machine where any of those is missing or
shadowed by a broken namespace package, the affected tests skip.
"""

import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _numpy_plyfile_work():
    try:
        import numpy as np
        import plyfile  # noqa: F401
        return hasattr(np, "asarray")
    except Exception:
        return False


def _torch_works():
    try:
        import torch
        return hasattr(torch, "manual_seed")
    except Exception:
        return False


def _write_ply(path, xyz, dc, instance_id=None, semantic_id=None):
    import numpy as np
    from plyfile import PlyData, PlyElement

    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    if semantic_id is not None:
        names.append("semantic_id")
    if instance_id is not None:
        names.append("instance_id")
    vertex = np.empty(len(xyz), dtype=[(name, "f4") for name in names])
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"] = (
        dc[:, 0], dc[:, 1], dc[:, 2])
    if semantic_id is not None:
        vertex["semantic_id"] = semantic_id
    if instance_id is not None:
        vertex["instance_id"] = instance_id
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def _two_object_scene(seed=7):
    """Two separated clusters; cluster interiors are unlabelled."""
    import numpy as np

    rng = np.random.default_rng(seed)
    xyz_parts, dc_parts, ids_parts = [], [], []
    for centre, colour, ident in (
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1),
            ((10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2)):
        shell = rng.normal(0.0, 0.25, size=(120, 3)) + centre
        inner = rng.normal(0.0, 0.08, size=(40, 3)) + centre
        xyz_parts.append(np.concatenate([shell, inner]))
        dc_parts.append(np.tile(np.array(colour), (160, 1)))
        ids_parts.append(np.concatenate(
            [np.full(120, ident), np.zeros(40)]))
    return (
        np.concatenate(xyz_parts).astype(np.float32),
        np.concatenate(dc_parts).astype(np.float32),
        np.concatenate(ids_parts).astype(np.int64),
    )


@unittest.skipUnless(_numpy_plyfile_work(), "working numpy/plyfile not available")
class LoaderTests(unittest.TestCase):
    def test_loader_reads_ply_without_identity_properties(self):
        import numpy as np
        import identity_completion

        xyz, dc, _ = _two_object_scene()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stock.ply"
            _write_ply(path, xyz, dc)
            scene = identity_completion.load_gaussians(path)
        self.assertFalse(scene["has_instance_id"])
        self.assertFalse(scene["has_semantic_id"])
        self.assertEqual(scene["count"], len(xyz))
        self.assertTrue(np.array_equal(
            scene["arrays"]["instance_id"], np.zeros(len(xyz), dtype=np.float32)))

    def test_loader_reads_ply_with_identity_properties(self):
        import numpy as np
        import identity_completion

        xyz, dc, ids = _two_object_scene()
        sem = np.zeros(len(xyz), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labelled.ply"
            _write_ply(path, xyz, dc, instance_id=ids.astype(np.float32),
                       semantic_id=sem)
            scene = identity_completion.load_gaussians(path)
            out = Path(tmp) / "roundtrip.ply"
            identity_completion.save_gaussians(scene, out)
            again = identity_completion.load_gaussians(out)
        self.assertTrue(scene["has_instance_id"])
        self.assertTrue(scene["has_semantic_id"])
        self.assertTrue(np.array_equal(
            scene["arrays"]["instance_id"], ids.astype(np.float32)))
        self.assertTrue(np.array_equal(
            again["arrays"]["instance_id"], ids.astype(np.float32)))
        self.assertTrue(np.array_equal(again["arrays"]["x"], xyz[:, 0]))


@unittest.skipUnless(
    _numpy_plyfile_work() and _torch_works(),
    "working numpy/plyfile/torch not available")
class FillTests(unittest.TestCase):
    def _complete(self, xyz, dc, ids):
        import identity_completion

        return identity_completion.complete_identities(
            xyz, dc, ids, steps=400, batch_size=8192, seed=3, device="cpu")

    def test_fill_only_changes_unlabelled_gaussians(self):
        import numpy as np

        xyz, dc, ids = _two_object_scene()
        new_ids, summary = self._complete(xyz, dc, ids)
        labelled = ids != 0
        self.assertTrue(np.array_equal(new_ids[labelled], ids[labelled]))
        self.assertNotIn("skipped", summary)
        self.assertGreater(summary["num_filled"], 0)

    def test_fill_preserves_count_order_position_and_colour(self):
        import numpy as np
        import identity_completion

        xyz, dc, ids = _two_object_scene()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            _write_ply(src, xyz, dc, instance_id=ids.astype(np.float32))
            rc = identity_completion.main(
                ["--input", str(src), "--output", str(dst),
                 "--steps", "400", "--device", "cpu", "--seed", "3"])
            self.assertEqual(rc, 0)
            scene = identity_completion.load_gaussians(dst)
        self.assertEqual(scene["count"], len(xyz))
        for name, column in (("x", xyz[:, 0]), ("y", xyz[:, 1]),
                             ("z", xyz[:, 2]), ("f_dc_0", dc[:, 0]),
                             ("f_dc_1", dc[:, 1]), ("f_dc_2", dc[:, 2])):
            self.assertTrue(
                np.array_equal(scene["arrays"][name], column),
                f"property {name} changed")
        out_ids = scene["arrays"]["instance_id"].astype(np.int64)
        self.assertTrue(np.array_equal(out_ids[ids != 0], ids[ids != 0]))

    def test_unlabelled_interior_gets_the_surrounding_object_identity(self):
        import numpy as np

        xyz, dc, ids = _two_object_scene()
        new_ids, summary = self._complete(xyz, dc, ids)
        self.assertNotIn("skipped", summary)
        inner_first = new_ids[120:160]
        inner_second = new_ids[280:320]
        self.assertGreater(float(np.mean(inner_first == 1)), 0.9)
        self.assertGreater(float(np.mean(inner_second == 2)), 0.9)


if __name__ == "__main__":
    unittest.main()
