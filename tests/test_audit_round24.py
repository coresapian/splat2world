"""Round 24 isolation probes (board update 395): the warned
set is left as it was found after the warning tests, and the
fresh-interpreter rate test's child environment is cleared of
the test session's SPLAT2WORLD_* variables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api
from test_audit_round22 import _rate_max_in_fresh_interpreter


def test_warned_set_left_as_found():
    # Runs after the round 20 and 22 files in a full-suite run:
    # their warning tests armed and fired the entry, and their
    # discard-after fixtures must have removed it again. (Run
    # alone, nothing added it and this passes trivially; its
    # value is in the full run, where it failed before round 24.)
    assert "not-an-address" not in api._INVALID_PROXY_WARNED


def test_bucket_child_environment_is_cleared(monkeypatch):
    monkeypatch.setenv("SPLAT2WORLD_TRUSTED_PROXIES", "parent-sentinel")
    value, _err, proxies = _rate_max_in_fresh_interpreter("3")
    assert value == 3
    assert proxies == "<absent>"
