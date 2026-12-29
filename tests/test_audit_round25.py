"""Regression tests for round 25 (board update 398): a digit
string past the interpreter's conversion limit falls back to
the default instead of crashing the import, and the bounded
warning echo escapes control characters."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api


def test_huge_digit_string_falls_back_instead_of_crashing(monkeypatch, capsys):
    # 5,000 digits is past the interpreter's conversion limit
    # (4,300 by default): the grammar accepts the string, and
    # the conversion must not raise.
    for raw in ("9" * 5000, "0" * 5000):
        monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
        assert api._rate_max() == 120
    assert "not a positive whole number" in capsys.readouterr().err


def test_bounded_echo_escapes_control_characters(monkeypatch, capsys):
    raw = "a\nb\x1b[31mRED"
    monkeypatch.setenv("SPLAT2WORLD_API_RATE_MAX_PER_MIN", raw)
    assert api._rate_max() == 120
    err = capsys.readouterr().err
    # No verbatim control characters: the escape byte is gone,
    # the only newline is the warning's own line ending, and
    # the escaped forms are what appears instead.
    assert "\x1b" not in err
    assert err.count("\n") == 1
    assert "\\n" in err
    assert "\\x1b" in err
