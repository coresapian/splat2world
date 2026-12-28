"""Tests for the Depth Pro 2 runner and its gating integration.

Every test runs with a fake adapter that follows the shared adapter's
contract (writes ``.depth.npy`` / ``.sky.npy`` files and returns a
view record), or with bundle views built directly in the test. No
test needs the adapter package, the upstream model, model weights, a
network, or a graphics card.
"""

import sys
import types
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _numpy_works():
    try:
        import numpy  # noqa: F401
    except Exception:
        return False
    return True


def _gating_deps_work():
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except Exception:
        return False
    return True


class FakeAdapter:
    """Shared-adapter-shaped fake: a two-level depth per image.

    The left half sits at 5 metres, the right half at 10 metres, and
    the top row is sky (infinite depth). The focal length is a fixed
    321.0 pixels so tests can check it lands in the bundle index.
    """

    def __init__(self):
        self.calls = []

    def run_image(self, image_path, output_dir, model_name="depthpro2-s",
                  model=None):
        import numpy as np

        self.calls.append((str(image_path), model_name))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        depth = np.full((6, 8), 5.0, dtype=np.float32)
        depth[:, 4:] = 10.0
        depth[0, :] = np.inf
        sky = ~np.isfinite(depth)
        np.save(output_dir / f"{stem}.depth.npy", depth)
        np.save(output_dir / f"{stem}.sky.npy", sky)
        return {
            "view": stem,
            "depth_file": f"{stem}.depth.npy",
            "sky_file": f"{stem}.sky.npy",
            "preview_file": None,
            "width": 8,
            "height": 6,
            "focallength_px": 321.0,
            "model": model_name,
            "depth_source": "depth-pro-2",
            "stats": {"finite_fraction": 0.8333},
        }


@unittest.skipUnless(_numpy_works(), "numpy unavailable")
class DepthBundleTests(unittest.TestCase):
    def test_bundle_format_matches_saved_intermediates(self):
        import json
        import tempfile

        import numpy as np

        import depthpro2_runner as runner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = [root / "view_a.jpg", root / "view_b.jpg"]
            for image in images:
                image.write_bytes(b"fake")
            fake = FakeAdapter()
            index = runner.run_depth_bundle(
                images, root / "depths", adapter_module=fake
            )
            self.assertEqual(index["depth_source"], "depth-pro-2")
            self.assertEqual(index["model"], "depthpro2-s")
            self.assertEqual(len(index["views"]), 2)
            on_disk = json.loads((root / "depths" / "index.json").read_text())
            self.assertEqual(on_disk, index)
            for view, name in zip(index["views"], ("view_a", "view_b")):
                self.assertEqual(view["image"], f"{name}.jpg")
                self.assertEqual(view["focallength_px"], 321.0)
                depth = np.load(root / "depths" / view["files"]["depth"])
                sky = np.load(root / "depths" / view["files"]["sky"])
                self.assertEqual(depth.dtype, np.float32)
                self.assertEqual(depth.shape, (6, 8))
                self.assertEqual(sky.dtype, bool)
                self.assertTrue(sky[0, :].all())
                self.assertFalse(sky[1:, :].any())
            # One adapter call per image, never batched.
            self.assertEqual(len(fake.calls), 2)

            loaded = runner.load_depth_bundle(root / "depths")
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["depth_source"], "depth-pro-2")
            self.assertEqual(loaded[0]["focallength_px"], 321.0)

    def test_missing_adapter_reports_install_command(self):
        import depthpro2_runner as runner

        saved = sys.modules.get("depth_pro_2_adapter")
        sys.modules["depth_pro_2_adapter"] = None
        try:
            with self.assertRaises(RuntimeError) as caught:
                runner.load_adapter()
        finally:
            if saved is None:
                sys.modules.pop("depth_pro_2_adapter", None)
            else:
                sys.modules["depth_pro_2_adapter"] = saved
        self.assertIn("[depthpro2]", str(caught.exception))
        # An injected module is used as-is.
        marker = types.SimpleNamespace()
        self.assertIs(runner.load_adapter(marker), marker)

    def test_candidate_arrays_zero_sky_and_invalid(self):
        import numpy as np

        import depthpro2_runner as runner

        depth = np.array([[5.0, np.inf], [0.0, 8.0]], dtype=np.float32)
        sky = np.array([[False, True], [False, False]])
        views = [
            {
                "image": "v.jpg",
                "depth": depth,
                "sky": sky,
                "focallength_px": 100.0,
                "depth_source": "depth-pro-2",
                "model": "depthpro2-s",
            }
        ]
        depths, confs, valids, skies = runner.candidate_arrays(views)
        self.assertTrue((depths[0] == np.array([[5.0, 0.0], [0.0, 8.0]])).all())
        self.assertTrue((valids[0] == np.array([[True, False], [False, True]])).all())
        self.assertTrue((confs[0] == valids[0].astype(np.float32)).all())
        self.assertTrue((skies[0] == sky).all())


@unittest.skipUnless(_gating_deps_work(), "numpy or cv2 unavailable")
class GateIntegrationTests(unittest.TestCase):
    """Depth Pro 2 bundle views through the shared gating."""

    def _bundle_views(self):
        import numpy as np

        # Candidate surface at 20 m; splat will sit at 10 m, so the
        # one global scale is 0.5. Top row is sky.
        depth = np.full((12, 16), 20.0, dtype=np.float32)
        depth[0, :] = np.inf
        sky = ~np.isfinite(depth)
        view = {
            "image": "v.jpg",
            "depth": depth,
            "sky": sky,
            "focallength_px": 999.0,
            "depth_source": "depth-pro-2",
            "model": "depthpro2-s",
        }
        return [dict(view), dict(view)]

    def test_gate_records_source_and_applies_restricted_roles(self):
        import numpy as np

        from depth_validation_gating import GateConfig

        import depthpro2_runner as runner

        h, w = 12, 16
        splat_depth = np.full((h, w), 10.0, dtype=np.float32)
        splat_opacity = np.ones((h, w), dtype=np.float32)
        splat_opacity[:, :6] = 0.2  # fill-eligible strip
        splat_depth[5:8, 10:13] = 4.0  # floater block, high opacity

        bundles, metadata = runner.gate_depth_bundle(
            [splat_depth, splat_depth.copy()],
            [splat_opacity, splat_opacity.copy()],
            self._bundle_views(),
            gate_config=GateConfig(d_min=0.5, d_max=50.0, min_floater_blob_px=1),
        )
        # The source is recorded honestly, with the gating summary.
        self.assertEqual(metadata["depth_source"], "depth-pro-2")
        self.assertEqual(metadata["model"], "depthpro2-s")
        self.assertAlmostEqual(metadata["gating"]["global_scale"], 0.5, places=5)

        bundle = bundles[0]
        # Validation: the floater block is flagged and masked out.
        self.assertTrue(bundle.floater_mask[5:8, 10:13].all())
        self.assertTrue((bundle.splat_only_depth[5:8, 10:13] == 0.0).all())
        # Fill: only the low-opacity strip, at the reconciled depth,
        # and never the sky row. (The edge guard also holds a band
        # below the sky row out of the fill.)
        self.assertTrue(bundle.fill_mask[:, :6].any())
        self.assertFalse(bundle.fill_mask[0, :].any())
        self.assertTrue((bundle.splat_plus_fill_depth[5:, :6] == 10.0).all())
        # High-opacity non-floater pixels keep the splat depth.
        self.assertTrue((bundle.splat_plus_fill_depth[10:, 10:] == 10.0).all())

    def test_gate_accepts_candidate_at_a_different_resolution(self):
        import numpy as np

        from depth_validation_gating import GateConfig

        import depthpro2_runner as runner

        # Candidate bundle at twice the splat resolution, as a real
        # run produces (model output 1920x1080 against splat
        # intermediates at half size). The sky rows are the top two
        # candidate rows, one splat row after resampling.
        depth = np.full((24, 32), 20.0, dtype=np.float32)
        depth[:2, :] = np.inf
        view = {
            "image": "v.jpg",
            "depth": depth,
            "sky": ~np.isfinite(depth),
            "focallength_px": 999.0,
            "depth_source": "depth-pro-2",
            "model": "depthpro2-s",
        }
        h, w = 12, 16
        splat_depth = np.full((h, w), 10.0, dtype=np.float32)
        splat_opacity = np.ones((h, w), dtype=np.float32)
        splat_opacity[:, :6] = 0.2  # fill-eligible strip

        bundles, metadata = runner.gate_depth_bundle(
            [splat_depth],
            [splat_opacity],
            [view],
            gate_config=GateConfig(d_min=0.5, d_max=50.0, min_floater_blob_px=1),
        )
        self.assertEqual(metadata["depth_source"], "depth-pro-2")
        bundle = bundles[0]
        self.assertEqual(bundle.splat_plus_fill_depth.shape, (h, w))
        # Sky is never filled, at either resolution.
        self.assertFalse(bundle.fill_mask[0, :].any())


if __name__ == "__main__":
    unittest.main()
