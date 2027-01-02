"""Integration test for the Physika settle step.

Needs the physics extra installed (pip install -e ".[physics]") and a
Blender profile with the Physika extension. Run:

    python -m pytest tests/test_physics_settle.py -v
"""
import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
MESH = ROOT / "prop-prototype" / "truck_target.ply"
OUT = Path(os.environ.get("PHYSICS_TEST_OUT", "physics-test-output"))


def test_render_still_is_maximum_quality():
    # settled_final.png is a deliverable still: full Cycles
    # sample count, adaptive sampling off, 16-bit lossless PNG.
    from physics_settle import RENDER_SCRIPT

    assert "scene.cycles.samples = 4096" in RENDER_SCRIPT
    assert "scene.cycles.use_adaptive_sampling = False" in RENDER_SCRIPT
    assert 'scene.render.image_settings.color_depth = "16"' in RENDER_SCRIPT
    assert "scene.render.resolution_percentage = 100" in RENDER_SCRIPT


def test_truck_mesh_settles():
    pytest.importorskip(
        "physika_adapter",
        reason='physics extra not installed (pip install -e ".[physics]")',
    )
    from physics_settle import settle_reconstructed_mesh

    result = settle_reconstructed_mesh(MESH, OUT, material="steel", frames=48)
    assert Path(result["blend"]).exists()
    still = Path(result["still"])
    assert still.exists() and still.stat().st_size > 10_000
    assert result["settled_below_drop"], result
