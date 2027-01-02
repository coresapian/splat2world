"""Lossless harmonics and media: full coefficients carried, saved
frames are lossless PNG, live JPEG is a labelled distribution copy."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_identity_completion_uses_full_harmonics():
    text = (ROOT / "identity_completion.py").read_text()
    assert 'name.startswith("f_rest_")' in text
    assert "harmonic_names" in text


def test_instance_recon_carries_full_harmonics():
    text = (ROOT / "instance_recon.py").read_text()
    assert 'name.startswith("f_rest_")' in text
    assert "sh_degree=splat[\"sh_degree\"]" in text
    assert "colours.clamp" not in text


def test_saved_frames_lossless_png():
    text = (ROOT / "wildtrack3d-live" / "server.py").read_text()
    assert "{i:04d}.png" in text
    assert "quality=90" not in text
    assert "Distribution copy only" in text
    assert "media_type='image/png'" in text
