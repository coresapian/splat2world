"""Round 22: the four enumerated test tails from the round 20
re-review. The warning pin covers all five refused forms, not
just the two round 20 added; the warn-once behaviour of the
invalid-entry set is pinned; the header pin covers the
reasoning clause, not just the link-local conclusion; and the
rate-limit environment value is pinned end to end in a fresh
interpreter, not only through the helper."""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import api


def test_warning_pin_covers_all_five_refused_forms(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "not-an-address")
    api._INVALID_PROXY_WARNED.discard("not-an-address")
    assert api._trusted_proxies() == set()
    err = capsys.readouterr().err
    for form in ("hostnames", "CIDR ranges", "ports",
                 "unspecified addresses", "scope ids"):
        assert form in err, form


def test_invalid_entry_warns_once_per_process(monkeypatch, capsys):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "not-an-address")
    api._INVALID_PROXY_WARNED.discard("not-an-address")
    api._trusted_proxies()
    api._trusted_proxies()
    err = capsys.readouterr().err
    assert err.count("entry 'not-an-address'") == 1


def test_header_pin_covers_the_reasoning_clause():
    text = " ".join((ROOT / "api.py").read_text().split())
    assert "with no scope to name an interface" in text


def _rate_max_in_fresh_interpreter(value):
    env = dict(os.environ, SPLAT2WORLD_API_RATE_MAX_PER_MIN=value)
    out = subprocess.run(
        [sys.executable, "-c", "import api; print(api._API_RATE_MAX)"],
        capture_output=True, text=True, cwd=str(ROOT), env=env,
        timeout=120)
    assert out.returncode == 0, out.stderr
    return int(out.stdout.strip()), out.stderr


def test_bucket_environment_value_end_to_end():
    value, err = _rate_max_in_fresh_interpreter("2")
    assert value == 2
    assert "not a positive whole number" not in err
    value, err = _rate_max_in_fresh_interpreter("abc")
    assert value == 120
    assert "not a positive whole number" in err
